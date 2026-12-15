"""Portfolio summary, segment analysis and stress testing."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.portfolio.intelligence import GROUPS, concentration, kpis, segments, with_group
from src.portfolio.stress import SCENARIOS, Scenario, run_stress
from src.policies.engine import ELIGIBLE, NEEDS_INFO, NOT_ELIGIBLE, OUTSIDE, REVIEW
from ui.components import bars, figure, pct, tiles, usd_short
from ui.theme import AMBER, BLUE, GREEN, GREY, RED, RISK_COLOR

STATUS_COLOR = {ELIGIBLE: GREEN, REVIEW: AMBER, NOT_ELIGIBLE: RED, NEEDS_INFO: GREY, OUTSIDE: "#475569"}


def summary(batch: pd.DataFrame, policy) -> None:
    k = kpis(batch)
    tiles([("Customers", f"{k['customers']:,}", f"{k['scored']:,} scored"), ("Requested lending", usd_short(k["total_requested"])),
           ("Average default probability", pct(k["average_pd"]), f"{pct(k['exposure_weighted_pd'])} weighted by loan size"),
           ("Expected credit loss", usd_short(k["expected_credit_loss"]), "If every application were funded")])
    tiles([("Expected profit", usd_short(k["expected_profit"]), "If every application were funded"), ("Eligible", f"{k['eligible']:,}", f"{policy.name} policy"),
           ("Manual review", f"{k['manual_review']:,}"), ("Not eligible", f"{k['not_eligible']:,}",
                                                          f"{k['needs_information'] + k['outside_domain']:,} more need information or are outside the model")])
    c = st.columns(2, gap="medium")
    r = segments(batch, "Risk category")
    with c[0]:
        bars(r["segment"], r["customers"], "Customers by risk category", "risk_dist", color=[RISK_COLOR[s] for s in r["segment"]], fmt=",.0f", height=270)
    s = batch["policy_status"].value_counts().reindex(list(STATUS_COLOR)).dropna()
    with c[1]:
        bars(s.index, s.values, "Policy results", "policy_dist", color=[STATUS_COLOR[i] for i in s.index], fmt=",.0f", height=270, horizontal=True)


def render(batch: pd.DataFrame) -> None:
    st.caption("These are proposed applications, not funded loans. The model was built for decisions at application and is not validated for monitoring existing accounts.")
    c = st.columns([1, 1.6], gap="medium")
    group = c[0].selectbox("Break down by", list(GROUPS), key="k_seg_group", persist_state="session")
    names = segments(batch, group)
    keep = c[1].multiselect("Show only these segments", names["segment"], key=f"k_seg_f_{group}", persist_state="session")
    t = names[names["segment"].isin(keep)] if keep else names
    a, b = st.columns(2, gap="medium")
    with a:
        bars(t["segment"], 100 * t["average_pd"].fillna(0), "Average default probability (%)", "seg_pd", fmt=".1f", horizontal=True, height=max(250, 34 * len(t) + 70))
    with b:
        bars(t["segment"], t["expected_profit"], "Expected profit (USD)", "seg_profit", color=[GREEN if v >= 0 else RED for v in t["expected_profit"]],
             fmt=",.0f", horizontal=True, height=max(250, 34 * len(t) + 70))
    n = st.column_config.NumberColumn
    st.dataframe(t, hide_index=True, key="seg_table", column_config={
        "segment": group, "customers": "Customers", "exposure": n("Exposure", format="$%,.0f"), "average_pd": n("Average PD", format="percent"),
        "expected_credit_loss": n("Expected loss", format="$%,.0f"), "expected_profit": n("Expected profit", format="$%,.0f"),
        "exposure_weighted_pd": n("Weighted PD", format="percent"), "share_of_exposure": n("Share of exposure", format="percent")})
    con = concentration(batch)
    st.caption(f"Concentration by purpose: {con['largest_segment']} holds {pct(con['largest_share'])} of exposure. The Herfindahl index is {con['hhi']:.2f}, where 1 means a single purpose.")
    pick = st.selectbox("See the customers in a segment", [None, *t["segment"]], format_func=lambda v: "Choose a segment" if v is None else v, key=f"k_seg_d_{group}", persist_state="session")
    if pick:
        m = pd.Series(with_group(batch, group), index=batch.index).astype(str) == pick
        st.dataframe(batch.loc[m, ["customer_id", "loan_amnt", "predicted_pd", "risk_category", "expected_profit", "policy_status"]], hide_index=True, height=260, key="seg_drill",
                     column_config={"customer_id": "Customer ID", "loan_amnt": n("Loan", format="$%,.0f"), "predicted_pd": n("Default probability", format="percent"),
                                    "risk_category": "Risk", "expected_profit": n("Expected profit", format="$%,.0f"), "policy_status": "Policy recommendation"})


def stress(batch: pd.DataFrame, a) -> None:
    scope = st.radio("Loans to stress", ["All scored applications", "Eligible applications only"], horizontal=True, key="k_stress_scope", persist_state="session")
    d = batch if scope.startswith("All") else batch[batch["policy_status"] == ELIGIBLE]
    st.markdown("**Custom scenario**")
    c = st.columns(4, gap="medium")
    custom = Scenario("Custom scenario", c[0].number_input("Default probability multiplier", 0.1, 10.0, 1.5, 0.1, key="k_stress_pd", persist_state="session"),
                      c[1].number_input("Added loss given default (pts)", -50.0, 80.0, 8.0, 1.0, key="k_stress_lgd", persist_state="session"),
                      c[2].number_input("Added funding cost (pts)", -5.0, 20.0, 1.0, 0.25, key="k_stress_fund", persist_state="session"),
                      c[3].number_input("Exposure (% of loan)", 10.0, 200.0, 100.0, 5.0, key="k_stress_exp", persist_state="session") / 100)
    if d["predicted_pd"].notna().sum() == 0:
        st.info("No scored loans match this choice.")
        return
    t = run_stress(d, a, [*SCENARIOS, custom])
    fig = go.Figure()
    for col, name, color in (("expected_credit_loss", "Expected credit loss", RED), ("expected_profit", "Expected profit", BLUE)):
        fig.add_bar(x=t["scenario"], y=t[col], name=name, marker_color=color, text=[usd_short(v) for v in t[col]], textposition="outside", cliponaxis=False)
    fig.update_layout(title="Loss and profit by scenario (USD)", barmode="group")
    figure(fig, "stress_chart", 350)
    n = st.column_config.NumberColumn
    st.dataframe(t, hide_index=True, key="stress_table", column_config={
        "scenario": "Scenario", "exposure": n("Exposure", format="$%,.0f"), "expected_credit_loss": n("Expected loss", format="$%,.0f"), "expected_profit": n("Expected profit", format="$%,.0f"),
        "exposure_weighted_pd": n("Weighted PD", format="percent"), "loss_rate_pct": n("Loss rate", format="%.1f%%"),
        "expected_credit_loss_change": n("Loss change", format="$%,.0f"), "expected_profit_change": n("Profit change", format="$%,.0f"), "exposure_weighted_pd_change": n("PD change", format="percent")})
    st.caption("Mild downturn: default probability x1.3, loss given default +5 points, funding +0.5 points. Severe downturn: x1.8, +12 points, +1.5 points. "
               "These are hypothetical settings. The model does not predict recessions. Stressed probabilities are capped at 100% and contract rates stay fixed.")
