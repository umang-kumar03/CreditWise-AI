"""Financial formulas, what-if, policies, stress tests."""
import numpy as np
import pandas as pd
import pytest

from src.finance import engine as E
from src.inference.assessment import add_finance, assess, what_if
from src.policies.engine import ELIGIBLE, NEEDS_INFO, NOT_ELIGIBLE, OUTSIDE, REVIEW, Policy, compare_policies, policy_summary
from src.portfolio.stress import Scenario, run_stress, stressed_pd


def test_installment_known_values():
    assert E.monthly_installment(10000, 12, 36) == pytest.approx(332.143, abs=1e-3)
    assert E.monthly_installment(3600, 0, 36) == 100


@pytest.mark.parametrize("rate,n", [(5, 36), (13.99, 36), (24, 60), (0, 36)])
def test_schedule_closes_and_matches_closed_form(rate, n):
    s = E.amortization_schedule(10000, rate, n)
    assert s["closing_balance"].iloc[-1] == pytest.approx(0, abs=1e-6) and s["principal"].sum() == pytest.approx(10000)
    assert s["interest"].sum() == pytest.approx(E.monthly_installment(10000, rate, n) * n - 10000, abs=1e-6)
    assert s["opening_balance"].sum() / 12 == pytest.approx(float(E.balance_years(10000, rate, n)), rel=1e-9)


def test_expected_loss_formula():
    assert E.expected_credit_loss(.1, .6, 10000) == pytest.approx(600)


def test_profit_identity_and_no_principal_in_income(assumptions):
    f = E.evaluate_loans([.1, .3], [10000, 20000], [36, 60], assumptions, [12, 18])
    assert np.allclose(f["expected_profit"], f["expected_interest_income"] - f["expected_credit_loss"] - f["funding_cost"] - f["operating_cost"])
    contract = E.monthly_installment([10000, 20000], [12, 18], [36, 60]) * [36, 60] - [10000, 20000]
    assert (f["expected_interest_income"] < contract).all()


def test_expected_profit_is_the_probability_weighted_outcome(assumptions):
    p = .23
    good, bad = E.outcome_profit([0, 1], [15000] * 2, [36] * 2, assumptions, [14] * 2)
    assert E.evaluate_loans([p], [15000], [36], assumptions, [14])["expected_profit"][0] == pytest.approx((1 - p) * good + p * bad)


def test_breakeven_probability_gives_zero_profit(assumptions):
    b = E.evaluate_loans([.1], [15000], [36], assumptions, [14])["breakeven_pd"][0]
    assert E.evaluate_loans([b], [15000], [36], assumptions, [14])["expected_profit"][0] == pytest.approx(0, abs=1e-6)


def test_sure_default_loses_lgd_and_costs(assumptions):
    a = assumptions.with_(phi_default_36=0.0, funding_cost_pct=0, operating_cost_pct=0, lgd_36_pct=50)
    assert E.evaluate_loans([1.0], [10000], [36], a)["expected_profit"][0] == pytest.approx(-5000)


def test_invalid_assumptions_are_rejected(assumptions):
    for kw in ({"lgd_36_pct": 120}, {"funding_cost_pct": -1}, {"phi_repaid_36": 1.2}):
        with pytest.raises(ValueError):
            assumptions.with_(**kw)


def test_changing_assumptions_never_changes_predictions(batch, assumptions):
    out = add_finance(batch, assumptions.with_(lgd_36_pct=90, funding_cost_pct=8))
    assert out["predicted_pd"].equals(batch["predicted_pd"]) and (out["expected_credit_loss"] != batch["expected_credit_loss"]).any()


def test_rate_scenarios_hold_pd_fixed(assumptions):
    t = E.rate_scenarios(.12, 10000, 36, [6, 12, 18], assumptions)
    assert t["expected_credit_loss"].nunique() == 1 and t["installment"].is_monotonic_increasing


def test_what_if_uses_the_production_model(predictor, customer, assumptions, policies):
    out = what_if(predictor, customer, {"loan_amnt": 8000, "term": 60}, assumptions, policies["Balanced"])
    direct = predictor.predict_pd(pd.DataFrame([customer, {**customer, "loan_amnt": 8000, "term": 60}]))
    assert np.allclose(out["predicted_pd"], direct) and set(out["model_version"]) == {predictor.version}


def test_what_if_rate_changes_dollars_only(predictor, customer, assumptions, policies):
    out = what_if(predictor, customer, {}, assumptions, policies["Balanced"], new_rate=20)
    assert out.loc["Original", "predicted_pd"] == out.loc["Scenario", "predicted_pd"]
    assert out.loc["Scenario", "expected_profit"] > out.loc["Original", "expected_profit"]


def test_what_if_rejects_unknown_inputs(predictor, customer, assumptions, policies):
    with pytest.raises(ValueError):
        what_if(predictor, customer, {"predicted_pd": .01}, assumptions, policies["Balanced"])


def _status(predictor, customer, a, pol, **kw):
    return assess(predictor, pd.DataFrame([{**customer, **kw}]), a, pol)[0].iloc[0]


def test_policy_statuses(predictor, customer, assumptions):
    p = _status(predictor, customer, assumptions, Policy())["predicted_pd"]
    open_ = Policy(max_pd=min(p + .1, .9), min_profit=-1e9, review_margin=.01)
    get = lambda pol=open_, **kw: _status(predictor, customer, assumptions, pol, **kw)["policy_status"]  # noqa: E731
    assert get() == ELIGIBLE
    assert get(open_.with_(max_pd=p + .005)) == REVIEW
    assert get(open_.with_(max_pd=p - .05)) == NOT_ELIGIBLE
    assert get(open_.with_(min_fico=800)) == NOT_ELIGIBLE
    assert get(dti=None) == NEEDS_INFO
    assert get(fico_score=600) == OUTSIDE and get(term=48) == OUTSIDE
    assert get(emp_length=None, mort_acc=None, revol_util=None) == REVIEW
    assert get(open_acc=30, total_acc=10) == REVIEW


def test_missing_critical_value_gets_no_probability(predictor, customer, assumptions, policies):
    r = _status(predictor, customer, assumptions, policies["Balanced"], annual_inc=None)
    assert np.isnan(r["predicted_pd"]) and r["risk_category"] == "Not scored" and "annual income" in r["policy_reason"]


def test_looser_policies_approve_more(batch, policies):
    t = compare_policies(batch, policies.values()).set_index("policy")
    assert t.loc["Conservative", "eligible"] < t.loc["Balanced", "eligible"] < t.loc["Aggressive", "eligible"]
    assert (t[["eligible", "manual_review", "not_eligible", "other"]].sum(axis=1) == len(batch)).all()


def test_policy_totals_match_the_rows(batch, policies):
    s, e = policy_summary(batch, policies["Balanced"]), batch[batch["policy_status"] == ELIGIBLE]
    assert s["eligible"] == len(e) and s["expected_profit"] == pytest.approx(e["expected_profit"].sum())
    assert s["exposure_weighted_pd"] == pytest.approx(np.average(e["predicted_pd"], weights=e["loan_amnt"]))


def test_stress_baseline_and_direction(batch, assumptions):
    t = run_stress(batch, assumptions).set_index("scenario")
    assert t.loc["Normal conditions", "expected_credit_loss"] == pytest.approx(batch["expected_credit_loss"].sum())
    assert t.loc["Normal conditions", "expected_profit_change"] == pytest.approx(0)
    assert t["expected_credit_loss"].is_monotonic_increasing and t["expected_profit"].is_monotonic_decreasing


def test_stress_keeps_probabilities_and_lgd_valid(batch, assumptions):
    assert stressed_pd([.1, .9], 5).tolist() == [.5, 1.0]
    t = run_stress(batch, assumptions, [Scenario("x", 10, 90, 0)])
    assert t["expected_credit_loss"][0] <= batch["loan_amnt"].sum() and t["exposure_weighted_pd"][0] <= 1


@pytest.mark.parametrize("p,loss,ead", [(-.1, .6, 10), (1.1, .5, 10), (.1, 1.1, 10), (.1, .5, -1), (.1, .5, np.inf)])
def test_invalid_loss_inputs(p, loss, ead):
    with pytest.raises(ValueError):
        E.expected_credit_loss(p, loss, ead)
