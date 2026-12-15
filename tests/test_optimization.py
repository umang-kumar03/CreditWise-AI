"""The optimizer respects every limit and is checked against brute force."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.optimization.portfolio import Constraints, compare_strategies, lp_bound, optimize
from src.policies.engine import ELIGIBLE, NOT_ELIGIBLE, REVIEW


def loans(n=12, seed=0):
    r = np.random.default_rng(seed)
    L, p = r.integers(2, 20, n) * 1000.0, r.uniform(.03, .3, n)
    return pd.DataFrame({"customer_id": [f"L{i}" for i in range(n)], "loan_amnt": L, "predicted_pd": p, "expected_credit_loss": p * .6 * L, "expected_profit": L * r.uniform(-.02, .12, n),
                         "purpose": r.choice(["car", "medical", "credit_card"], n), "policy_status": ELIGIBLE, "fico_score": 720, "dti": 10.0, "annual_inc": 90000.0})


CON = dict(budget=60000, max_expected_loss=4500, max_portfolio_pd=.14, max_per_customer=16000, max_purpose_share=.5, mip_gap=0)


def feasible(d, x, c):
    s = d[x]
    L = s["loan_amnt"].sum()
    return (L <= c.budget + 1e-6 and s["expected_credit_loss"].sum() <= c.max_expected_loss + 1e-6 and (s["loan_amnt"] * s["predicted_pd"]).sum() <= c.max_portfolio_pd * L + 1e-6
            and (s["loan_amnt"] <= c.max_per_customer).all() and (s.groupby("purpose")["loan_amnt"].sum() <= c.max_purpose_share * c.budget + 1e-6).all())


@pytest.mark.parametrize("seed", range(5))
def test_matches_brute_force(seed):
    d, c = loans(seed=seed), Constraints(**CON)
    best = max((d["expected_profit"].to_numpy()[np.array(x, bool)].sum() for x in product([0, 1], repeat=len(d)) if feasible(d, np.array(x, bool), c)))
    r = optimize(d, c)
    assert r["proven_optimal"] and feasible(d, r["chosen"], c) and r["expected_profit"] == pytest.approx(best, abs=.01)


def test_limits_hold_on_a_real_batch(batch):
    c = Constraints(budget=4e6, max_expected_loss=2e5, max_portfolio_pd=.1, max_per_customer=25000, max_purpose_share=.5)
    r = optimize(batch, c)
    assert r["feasible"] and feasible(batch, r["chosen"], c) and r["capital_allocated"] + r["capital_remaining"] == pytest.approx(4e6)
    assert (batch.loc[r["chosen"], "policy_status"] == ELIGIBLE).all()
    assert r["expected_profit"] <= lp_bound(batch, c) + 1


def test_ineligible_and_uncleared_review_are_never_selected():
    d = loans().assign(expected_profit=5000.0)
    d.loc[0, "policy_status"], d.loc[1, "policy_status"], d.loc[2, "policy_status"] = NOT_ELIGIBLE, REVIEW, REVIEW
    r = optimize(d, Constraints(budget=1e9), cleared_ids=["L0", "L2"])
    assert not r["chosen"][0] and not r["chosen"][1] and r["chosen"][2]


def test_no_candidates_is_reported_not_raised():
    r = optimize(loans().assign(policy_status=NOT_ELIGIBLE), Constraints(budget=1e5))
    assert not r["feasible"] and not r["proven_optimal"] and r["status"] == "No eligible candidates" and r["selected"] == 0


def test_infeasible_and_timeout_statuses(monkeypatch):
    from types import SimpleNamespace

    from src.optimization import portfolio
    for status, text in ((2, "Infeasible"), (1, "No solution found within the time limit")):
        monkeypatch.setattr(portfolio, "milp", lambda *a, _s=status, **k: SimpleNamespace(x=None, status=_s, mip_gap=None, mip_dual_bound=None))
        r = optimize(loans(), Constraints(budget=1e5))
        assert r["status"] == text and not r["feasible"] and not r["proven_optimal"]


def test_impossible_risk_limit_selects_nothing():
    r = optimize(loans(), Constraints(budget=1e5, max_portfolio_pd=.001))
    assert r["selected"] == 0 and r["expected_profit"] == 0


def test_time_limited_solution_is_not_called_optimal(monkeypatch):
    from src.optimization import portfolio
    real = portfolio.milp

    def slow(*a, **k):
        r = real(*a, **k)
        r.status = 1
        return r
    monkeypatch.setattr(portfolio, "milp", slow)
    r = optimize(loans(), Constraints(budget=5e4))
    assert r["feasible"] and not r["proven_optimal"] and "not proven" in r["status"]


def test_every_strategy_obeys_the_same_limits_and_none_beats_the_optimum(batch):
    c = Constraints(budget=4e6, max_expected_loss=2.4e5, max_portfolio_pd=.12, max_purpose_share=.6)
    t = compare_strategies(batch, c).set_index("strategy")
    assert len(t) == 5 and (t["capital_allocated"] <= 4e6).all() and (t["expected_credit_loss"] <= 2.4e5 + 1e-6).all() and (t["portfolio_pd"] <= .12 + 1e-9).all()
    same = t.drop(index="Traditional rules")["expected_profit"]
    assert same["Optimized portfolio"] >= same.max() - .001 * abs(same.max())


def test_bad_limits_are_rejected():
    for kw in ({"budget": 0}, {"budget": 1, "max_portfolio_pd": 1.5}, {"budget": 1, "max_expected_loss": -1}):
        with pytest.raises(ValueError):
            Constraints(**kw)
