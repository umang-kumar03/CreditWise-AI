"""Session state. Everything lives in the visitor's own session; nothing uploaded is cached globally or written to disk."""
from __future__ import annotations

import streamlit as st

from src.finance.engine import Assumptions, default_assumptions
from src.policies.engine import Policy, preset_policies

BATCH_RESULT_KEYS = ["bat_scored", "bat_validation", "bat_opt", "bat_outcomes", "bat_signature"]


def clear(*names: str) -> None:
    for n in names:
        st.session_state.pop(n, None)


def reset_individual() -> None:
    clear("ind_scored", "ind_inputs", *[k for k in st.session_state if isinstance(k, str) and k.startswith(("k_ind_", "k_wi_", "k_rate_"))])


def clear_batch_results() -> None:
    clear(*BATCH_RESULT_KEYS, *[k for k in st.session_state if isinstance(k, str) and k.startswith(("k_opt_", "k_seg_"))])


def remove_file() -> None:
    clear_batch_results()
    clear("bat_file", *[k for k in st.session_state if isinstance(k, str) and k.startswith("k_map_")])
    st.session_state["bat_nonce"] = st.session_state.get("bat_nonce", 0) + 1


def finance_panel(prefix: str, thresholds: dict, show_rate: bool) -> tuple[Assumptions, Policy]:
    """Financial assumptions and policy choice. Read live, so a change updates dollars without a new prediction."""
    d, pol = default_assumptions(), preset_policies(thresholds)
    k = f"k_{prefix}_a_"
    st.caption("These settings change dollar estimates and policy checks. They never change the predicted default probability.")
    c = st.columns(4)
    policy = c[0].selectbox("Lending policy", list(pol), index=1, key=k + "policy", persist_state="session")
    lgd36 = c[1].number_input("Loss if default, 36 months (%)", 0.0, 100.0, float(d.lgd_36_pct), 1.0, key=k + "lgd36", persist_state="session",
                              help="Loss given default as a share of original principal, after recoveries. Default measured on real Lending Club repayments.")
    lgd60 = c[2].number_input("Loss if default, 60 months (%)", 0.0, 100.0, float(d.lgd_60_pct), 1.0, key=k + "lgd60", persist_state="session")
    ead = c[3].number_input("Exposure at default (% of loan)", 0.0, 200.0, 100 * d.ead_factor, 5.0, key=k + "ead", persist_state="session")
    c = st.columns(4)
    fund = c[0].number_input("Funding cost (% a year)", 0.0, 100.0, d.funding_cost_pct, 0.25, key=k + "fund", persist_state="session")
    op = c[1].number_input("Operating cost (% of loan)", 0.0, 100.0, d.operating_cost_pct, 0.25, key=k + "op", persist_state="session")
    rate = d.interest_rate_pct
    if show_rate:
        rate = c[2].number_input("Interest rate if the file has none (%)", 0.0, 100.0, d.interest_rate_pct, 0.25, key=k + "rate", persist_state="session")
    return d.with_(lgd_36_pct=lgd36, lgd_60_pct=lgd60, ead_factor=ead / 100, funding_cost_pct=fund, operating_cost_pct=op, interest_rate_pct=rate), pol[policy]
