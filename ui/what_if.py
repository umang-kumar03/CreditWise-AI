"""Customer-level scenarios. Every scenario goes through the same saved model as the original prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features.schema import FIELDS, MODEL_INPUTS
from src.finance.engine import Assumptions, rate_scenarios
from src.inference.assessment import what_if
from src.inference.predictor import Predictor
from src.policies.engine import Policy
from ui.components import bars, figure, pct, usd
from ui.theme import AMBER, BLUE


def render(predictor: Predictor, r: pd.Series, a: Assumptions, policy: Policy) -> None:
    c = st.columns(5, gap="medium")
    loan = c[0].number_input("Scenario loan ($)", 1000.0, 40000.0, float(np.clip(r["loan_amnt"], 1000, 40000)), 500.0, format="%.0f", key="k_wi_loan", persist_state="session")
    term = c[1].selectbox("Scenario term (months)", [36, 60], index=int(r["term"] == 60), key="k_wi_term", persist_state="session")
    rate = c[2].number_input("Scenario rate (%)", 0.0, 60.0, float(min(r["interest_rate_pct"], 60)), 0.5, key="k_wi_rate", persist_state="session")
    dti = c[3].number_input("Scenario debt-to-income (%)", 0.0, 100.0, float(min(r["dti"], 100)), 1.0, key="k_wi_dti", persist_state="session")
    util = c[4].number_input("Scenario utilization (%)", 0.0, 150.0, float(min(r["revol_util"], 150)), 5.0, key="k_wi_util", persist_state="session")
    changes = {"loan_amnt": loan, "term": term, "dti": dti, "revol_util": util}
    original = {**{k: r[k] for k in MODEL_INPUTS}, "int_rate": r["interest_rate_pct"]}
    try:
        out = what_if(predictor, original, changes, a, policy, rate)
    except ValueError as e:
        st.error(str(e))
        return
    o, s = out.loc["Original"], out.loc["Scenario"]
    if not any(abs(float(original[k]) - float(v)) > 1e-9 for k, v in changes.items()) and abs(rate - r["interest_rate_pct"]) < 1e-9:
        st.info("Change a value above to compare a scenario with the original application.")
    m = st.columns(4)
    m[0].metric("Default probability", pct(s["predicted_pd"]), _pts(s["predicted_pd"] - o["predicted_pd"]), delta_color="inverse")
    m[1].metric("Expected credit loss", usd(s["expected_credit_loss"]), _d(s["expected_credit_loss"] - o["expected_credit_loss"]), delta_color="inverse")
    m[2].metric("Expected profit", usd(s["expected_profit"]), _d(s["expected_profit"] - o["expected_profit"]))
    m[3].metric("Monthly installment", usd(s["installment"], 2), _d(s["installment"] - o["installment"]), delta_color="off")
    rows = [("Loan amount", usd(o["loan_amnt"]), usd(s["loan_amnt"])), ("Term", f"{o['term']:.0f} months", f"{s['term']:.0f} months"),
            ("Interest rate", f"{o['interest_rate_pct']:.2f}%", f"{s['interest_rate_pct']:.2f}%"),
            ("Default probability", pct(o["predicted_pd"]), pct(s["predicted_pd"])), ("Risk category", o["risk_category"], s["risk_category"]),
            ("Expected credit loss", usd(o["expected_credit_loss"]), usd(s["expected_credit_loss"])),
            ("Expected profit", usd(o["expected_profit"]), usd(s["expected_profit"])),
            ("Policy recommendation", o["policy_status"], s["policy_status"])]
    left, right = st.columns([1.1, 1], gap="medium")
    left.dataframe(pd.DataFrame(rows, columns=["Measure", "Original", "Scenario"]), hide_index=True, key="wi_table")
    with right:
        fig = go.Figure()
        for name, x, col in (("Original", o, "#8FB4DE"), ("Scenario", s, BLUE)):
            y = [x["expected_interest_income"], x["expected_credit_loss"], x["expected_profit"]]
            fig.add_bar(name=name, x=["Interest income", "Credit loss", "Profit"], y=y, marker_color=col, text=[usd(v) for v in y], textposition="outside", cliponaxis=False)
        fig.update_layout(title="Expected dollars, original against scenario", barmode="group")
        figure(fig, "wi_chart", 320)
    if s["outside_domain"] or s["unusual_values"]:
        st.warning(f"This scenario is outside what the model learned from: {s['outside_domain'] or s['unusual_values']}. Treat the estimate with caution.")
    st.caption("The interest rate changes dollars only, because the risk model does not use it. Scenarios show how the model's estimate responds to "
               f"different inputs. They do not prove that changing a value would change this borrower's behavior. {FIELDS['dti'].label.split(' (')[0]} here excludes the new loan.")


def _pts(v: float) -> str | None:
    return f"{100 * v:+.1f} pts" if abs(v) >= 5e-4 else None


def _d(v: float) -> str | None:
    if abs(v) < 0.5:
        return None
    return f"{'-' if v < 0 else '+'}${abs(v):,.0f}"


def rates(r: pd.Series, a: Assumptions) -> None:
    lo, hi = st.slider("Interest rates to compare (%)", 2.0, 36.0, (6.0, 24.0), 0.5, key="k_rate_range", persist_state="session")
    t = rate_scenarios(r["predicted_pd"], r["loan_amnt"], int(r["term"]), np.round(np.linspace(lo, hi, 7), 2), a)
    show = t[["interest_rate_pct", "installment", "expected_interest_income", "funding_cost", "expected_credit_loss", "expected_profit", "breakeven_pd"]]
    cfg = {"interest_rate_pct": st.column_config.NumberColumn("Interest rate", format="%.2f%%"), "installment": st.column_config.NumberColumn("Installment", format="$%,.2f"),
           "breakeven_pd": st.column_config.NumberColumn("Break-even PD", format="percent")}
    cfg |= {c: st.column_config.NumberColumn(c.replace("_", " ").capitalize(), format="$%,.0f") for c in ("expected_interest_income", "funding_cost", "expected_credit_loss", "expected_profit")}
    st.dataframe(show, hide_index=True, column_config=cfg, key="rate_table")
    bars([f"{x:.2f}%" for x in t["interest_rate_pct"]], t["expected_profit"], "Expected profit by interest rate (USD)", "rate_chart",
         color=[BLUE if v >= 0 else AMBER for v in t["expected_profit"]], fmt=",.0f", height=300)
    st.caption("Default probability is held fixed here. In practice a higher rate raises the installment and may put off safer borrowers, "
               "so a higher rate does not guarantee more profit.")
