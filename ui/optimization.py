"""Portfolio optimization section."""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from src.optimization.portfolio import Constraints, compare_strategies, optimize
from src.policies.engine import REVIEW
from src.utils.config import load_config
from ui.components import bars, pct, tiles, usd, usd_short
from ui.policies import strategy_table
from ui.theme import BLUE


def _signature(batch: pd.DataFrame, a, policy) -> str:
    h = pd.util.hash_pandas_object(batch[["customer_id", "predicted_pd", "expected_profit", "expected_credit_loss", "policy_status"]], index=False)
    return hashlib.sha256(h.to_numpy().tobytes() + repr((a, policy)).encode()).hexdigest()


def current(batch: pd.DataFrame, a, policy) -> dict | None:
    """The stored solution, or None once anything it depended on has changed."""
    o = st.session_state.get("bat_opt")
    if o and o["signature"] != _signature(batch, a, policy):
        st.session_state.pop("bat_opt")
        st.session_state["bat_opt_stale"] = True
        return None
    return o


def render(batch: pd.DataFrame, a, policy) -> None:
    cfg = load_config()["optimization"]
    total = float(batch["loan_amnt"].sum())
    if st.session_state.pop("bat_opt_stale", False):
        st.info("The assumptions or policy changed, so the previous solution was removed. Run it again.")
    c = st.columns(4, gap="medium")
    budget = c[0].number_input("Lending budget ($)", 1000.0, 1e12, max(round(0.4 * total, -3), 1000.0), 10000.0, format="%.0f", key="k_opt_budget", persist_state="session")
    loss = c[1].number_input("Expected loss budget (% of budget)", 0.1, 100.0, 6.0, 0.5, key="k_opt_loss", persist_state="session") / 100 * budget
    ppd = c[2].number_input("Portfolio default limit (%)", 0.5, 100.0, 100 * policy.max_portfolio_pd, 0.5, key="k_opt_pd", persist_state="session") / 100
    share = c[3].number_input("Maximum share per loan purpose (%)", 1.0, 100.0, 60.0, 5.0, key="k_opt_share", persist_state="session") / 100
    c = st.columns([1, 1, 2], gap="medium")
    cap = c[0].number_input("Maximum loan per customer ($)", 500.0, 1e6, 35000.0, 1000.0, format="%.0f", key="k_opt_cap", persist_state="session")
    limit = c[1].number_input("Solver time limit (seconds)", 1, 60, int(cfg["time_limit_s"]), 1, key="k_opt_time", persist_state="session")
    review = batch.loc[batch["policy_status"] == REVIEW, "customer_id"].tolist()
    cleared = c[2].multiselect(f"Cleared after manual review ({len(review):,} waiting)", review[:1000], key="k_opt_cleared", persist_state="session",
                               help="Review cases are left out unless you clear them here.")
    with st.container(key="primary_optimize"):
        go = st.button("Optimize Portfolio", type="primary", key="btn_optimize", icon=":material/tune:")
    if go:
        con = Constraints(budget, loss, ppd, cap, share, float(limit), cfg["mip_gap"])
        with st.spinner("Choosing loans"):
            res = optimize(batch, con, cleared)
            strat = compare_strategies(batch, con, cleared, optimized=res)
        st.session_state["bat_opt"] = {"result": res, "strategies": strat, "constraints": con, "signature": _signature(batch, a, policy)}
        st.rerun()
    o = st.session_state.get("bat_opt")
    if not o:
        st.caption("The optimizer chooses whole loans to maximise total expected profit within every limit above. Loans that are not eligible are never chosen.")
        return
    r, con = o["result"], o["constraints"]
    (st.success if r["proven_optimal"] else st.warning)(f"{r['status']}. Solved in {r['runtime_s']:.2f} seconds from {r['candidates']:,} candidates.")
    if not r["feasible"]:
        st.markdown("No portfolio meets these limits. Raise the default limit or loss budget, choose a wider policy, or clear some review cases.")
        return
    tiles([("Loans selected", f"{r['selected']:,}"), ("Capital allocated", usd_short(r["capital_allocated"]), f"{usd_short(r['capital_remaining'])} left"),
           ("Expected profit", usd_short(r["expected_profit"])), ("Portfolio default probability", pct(r["portfolio_pd"]), f"Limit {pct(con.max_portfolio_pd)}")])
    if r["selected"] == 0:
        st.info("The best choice within these limits is to fund no loans.")
    t = o["strategies"]
    bars(t["strategy"], t["expected_profit"], "Expected profit by selection method, same limits (USD)", "opt_compare", color=[BLUE] + ["#9DBDE0"] * 4, fmt=",.0f", horizontal=True, height=290)
    strategy_table(t, "opt_table")
    binding = [x["constraint"].lower().replace("_", " ") for x in r["constraints"] if x["binding"]]
    st.caption(f"Expected credit loss {usd(r['expected_credit_loss'])}. " + (f"Limits reached: {', '.join(binding)}." if binding else "No limit is reached.")
               + " The results table above now shows which customers were selected.")
    ids = batch.loc[r["chosen"], ["customer_id", "loan_amnt", "predicted_pd", "expected_credit_loss", "expected_profit", "purpose"]]
    st.download_button("Download selected loans (CSV)", ids.to_csv(index=False), "selected_loans.csv", "text/csv", on_click="ignore", key="dl_selected")
