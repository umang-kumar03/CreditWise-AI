"""Policy simulator and the traditional against ML comparison."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.optimization.portfolio import Constraints, compare_strategies
from src.policies.engine import Policy, compare_policies, preset_policies
from src.utils.config import ARTIFACTS
from ui.components import bars, pct, usd_short
from ui.theme import BLUE, GREEN

N = st.column_config.NumberColumn


def render(predictor, batch: pd.DataFrame) -> None:
    presets = preset_policies(predictor.meta["thresholds"])
    saved: dict[str, Policy] = st.session_state.setdefault("saved_policies", {})
    st.markdown("**Custom policy**")
    b = presets["Balanced"]
    c = st.columns(4, gap="medium")
    name = c[0].text_input("Policy name", "Custom", key="k_pol_name", persist_state="session", max_chars=30).strip() or "Custom"
    max_pd = c[1].number_input("Maximum default probability (%)", 1.0, 90.0, 100 * b.max_pd, 0.5, key="k_pol_pd", persist_state="session") / 100
    margin = c[2].number_input("Manual review within (± pts)", 0.0, 20.0, 100 * b.review_margin, 0.5, key="k_pol_margin", persist_state="session") / 100
    fico = c[3].number_input("Minimum credit score", 300, 850, int(b.min_fico), 5, key="k_pol_fico", persist_state="session")
    c = st.columns(4, gap="medium")
    dti = c[0].number_input("Maximum debt-to-income (%)", 1.0, 100.0, float(b.max_dti), 1.0, key="k_pol_dti", persist_state="session")
    loan = c[1].number_input("Maximum loan ($)", 1000.0, 1e6, float(b.max_loan), 1000.0, format="%.0f", key="k_pol_loan", persist_state="session")
    profit = c[2].number_input("Minimum expected profit ($)", -5000.0, 50000.0, float(b.min_profit), 50.0, format="%.0f", key="k_pol_profit", persist_state="session")
    cap = c[3].number_input("Portfolio default limit (%)", 1.0, 100.0, 100 * b.max_portfolio_pd, 0.5, key="k_pol_cap", persist_state="session") / 100
    custom = Policy(name, max_pd, int(fico), dti, loan, profit, margin, cap)
    c = st.columns([1, 1, 3])
    if c[0].button("Save policy", width="stretch", key="btn_save_policy"):
        if name in presets:
            st.error("Choose a name that is not one of the three presets.")
        else:
            saved[name] = custom
    if saved and c[1].button("Remove saved", width="stretch", key="btn_clear_policies"):
        saved.clear()
    rows = [*presets.values(), *saved.values()] + ([] if saved.get(name) == custom or name in presets else [custom])
    t = compare_policies(batch, rows)
    left, right = st.columns(2, gap="medium")
    with left:
        bars(t["policy"], t["expected_profit"], "Expected profit from eligible loans (USD)", "pol_profit", color=GREEN, fmt=",.0f", height=290)
    with right:
        bars(t["policy"], 100 * t["exposure_weighted_pd"], "Exposure-weighted default probability (%)", "pol_pd", color=BLUE, fmt=".1f", height=290)
    st.dataframe(t, hide_index=True, key="pol_table", column_config={
        "policy": "Policy", "eligible": "Eligible", "manual_review": "Manual review", "not_eligible": "Not eligible", "other": "Not assessable",
        "exposure": N("Exposure", format="$%,.0f"), "expected_credit_loss": N("Expected loss", format="$%,.0f"), "expected_profit": N("Expected profit", format="$%,.0f"),
        "average_pd": N("Average PD", format="percent"), "exposure_weighted_pd": N("Weighted PD", format="percent"),
        "portfolio_limit": N("Portfolio limit", format="percent"), "within_portfolio_limit": "Within limit"})
    st.caption("The preset default limits were read from the validation window. The other limits are stated choices. Only eligible loans count towards exposure, loss and profit. "
               "To apply a preset to the results above, choose it under Financial Assumptions and Lending Policy.")


def traditional(batch: pd.DataFrame, a, policy) -> None:
    st.markdown("**On real 2014 loans with known outcomes**")
    d = json.loads((ARTIFACTS / "metrics" / "lending_comparison.json").read_text(encoding="utf-8"))
    t = pd.DataFrame(d["rows"])
    st.dataframe(t, hide_index=True, key="trad_hist", column_config={
        "approach": "Approach", "applicants_passing": N("Applicants passing"), "pass_rate": N("Pass rate", format="percent"),
        "defaults_screened_out": N("Defaults screened out", format="percent"), "funded_loans": "Loans funded", "capital_utilization": N("Capital used", format="percent"),
        "observed_charge_off_rate_funded": N("Observed charge-off rate", format="percent"), "expected_credit_loss": N("Expected loss", format="$%,.0f"),
        "expected_profit": N("Expected profit", format="$%,.0f"), "simulated_profit_given_outcomes": N("Simulated profit, real outcomes", format="$%,.0f")})
    r = {x["approach"]: x for x in d["rows"]}
    st.markdown(f"All three approaches chose from the same {d['applicants']:,} test loans with the same {usd_short(d['budget'])} budget. Among funded loans, the ML policy had the lowest observed "
                f"charge-off rate ({pct(r['ML policy']['observed_charge_off_rate_funded'])} against {pct(r['Traditional rules']['observed_charge_off_rate_funded'])} for traditional rules). "
                f"Optimized lending took more risk ({pct(r['Optimized lending']['observed_charge_off_rate_funded'])}) in exchange for higher-rate loans and the highest simulated profit.")
    st.caption("Charge-off rates are observed. Losses and profits are simulated with the default assumptions and each loan's historical rate. The data holds only loans that Lending Club approved, "
               "so this does not show how any approach would perform on all applicants.")
    st.markdown("**On your current customers (predictions only)**")
    c = st.columns(4, gap="medium")
    fico = c[0].number_input("Rule: minimum credit score", 300, 850, 690, 5, key="k_trad_fico", persist_state="session")
    dti = c[1].number_input("Rule: maximum debt-to-income (%)", 1.0, 100.0, 25.0, 1.0, key="k_trad_dti", persist_state="session")
    lti = c[2].number_input("Rule: maximum loan-to-income (%)", 1.0, 200.0, 35.0, 1.0, key="k_trad_lti", persist_state="session") / 100
    share = c[3].number_input("Budget (% of requests)", 1.0, 100.0, 40.0, 5.0, key="k_trad_budget", persist_state="session") / 100
    con = Constraints(budget=max(share * float(batch["loan_amnt"].sum()), 1), max_portfolio_pd=policy.max_portfolio_pd, time_limit_s=10)
    t = compare_strategies(batch, con, rules={"min_fico": fico, "max_dti": dti, "max_lti": lti})
    strategy_table(t.iloc[[4, 2, 0]], "trad_batch")


def strategy_table(t: pd.DataFrame, key: str) -> None:
    st.dataframe(t, hide_index=True, key=key, column_config={
        "strategy": "Strategy", "selected": "Loans", "capital_allocated": N("Capital used", format="$%,.0f"), "capital_remaining": N("Capital left", format="$%,.0f"),
        "capital_utilization": N("Utilization", format="percent"), "expected_profit": N("Expected profit", format="$%,.0f"),
        "expected_credit_loss": N("Expected loss", format="$%,.0f"), "portfolio_pd": N("Weighted PD", format="percent")})
