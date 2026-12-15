"""Data drift for the current batch, and evaluation once outcomes are known."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.monitoring import drift, outcomes
from src.utils.config import ARTIFACTS, DATA
from ui.components import figure, pct, tiles
from ui.theme import AMBER, BLUE, GREEN, GREY, RED

COLORS = {"Stable": GREEN, "Moderate": AMBER, "Severe": RED, "Not available": GREY}


def drift_section(batch: pd.DataFrame) -> None:
    r = drift.detect(batch[batch["predicted_pd"].notna()])
    (st.error if r["severe"] and r["reliable"] else st.warning if r["moderate"] or not r["reliable"] else st.success)(r["recommendation"])
    t = r["table"]
    fig = go.Figure(go.Bar(x=t["psi"], y=t["label"], orientation="h", marker_color=[COLORS[s] for s in t["severity"]], text=[f"{v:.3f}" for v in t["psi"]],
                           textposition="outside", cliponaxis=False))
    for x, name in ((0.10, "Moderate"), (0.25, "Severe")):
        fig.add_vline(x=x, line_dash="dot", line_color="#64748B", annotation_text=name, annotation_position="top")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=" ")
    st.markdown("**Population Stability Index by input**")
    figure(fig, "psi_chart", 560, legend=False)
    n = st.column_config.NumberColumn
    st.dataframe(t.drop(columns="feature"), hide_index=True, key="psi_table", column_config={
        "label": "Input", "psi": n("PSI", format="%.3f"), "reference": n("Training mean", format="%.2f"), "current": n("Current mean", format="%.2f"),
        "missing_change_pts": n("Missing rate change (pts)", format="%.1f"), "outside_range_pct": n("Outside training range", format="%.1f%%"), "severity": "Severity"})
    for x in r["alerts"]:
        st.warning(x)
    st.caption("Drift means the applicants look different from the 2012-2013 training loans. It does not prove that predictions got worse. Only real outcomes can show that: "
               "see Model Monitoring and Actual Outcomes below.")


def outcome_section(predictor) -> None:
    st.markdown("Upload outcomes for customers you assessed earlier. They are matched to the stored predictions by customer ID. The production model is never changed automatically.")
    c = st.columns(2, gap="large")
    pred_file = c[0].file_uploader("Stored predictions (results CSV from this app)", type="csv", key="out_pred", help="Leave empty to use the batch results in this session.")
    out_file = c[1].file_uploader("Actual repayment outcomes (CSV)", type="csv", key="out_act")
    b = st.columns(3)
    b[0].download_button("Outcomes template", (DATA / "templates" / "outcomes_template.csv").read_bytes(), "outcomes_template.csv", "text/csv", width="stretch", on_click="ignore", key="dl_out_t")
    if b[1].button("Run a synthetic example", width="stretch", key="btn_out_demo"):
        st.session_state["out_demo"] = True
    if st.session_state.get("out_demo") and b[2].button("Close the example", width="stretch", key="btn_out_close"):
        st.session_state["out_demo"] = False
    try:
        if out_file is not None:
            act = pd.read_csv(out_file)
            if pred_file is not None:
                p = pd.read_csv(pred_file).rename(columns={"Customer ID": "customer_id", "Default probability": "predicted_pd", "Model version": "model_version"})
                if not {"customer_id", "predicted_pd", "model_version"} <= set(p):
                    raise ValueError("The predictions file must be a results CSV downloaded from this app.")
            elif "bat_scored" in st.session_state:
                p = st.session_state["bat_scored"]
            else:
                st.info("Add the stored predictions file, or assess a batch first.")
                return
        elif st.session_state.get("out_demo"):
            st.warning("Synthetic customers and simulated outcomes for demonstration only. These metrics do not measure model performance.")
            h = pd.read_csv(DATA / "samples" / "synthetic_1000_customers.csv")
            p = h.assign(predicted_pd=predictor.predict_pd(h), model_version=predictor.version)
            act = pd.DataFrame({"customer_id": h.customer_id, "actual_outcome": np.random.default_rng(42).binomial(1, p.predicted_pd),
                                "outcome_date": "2020-01-01", "evaluation_horizon_months": h.term})
        else:
            return
        comp = json.loads((ARTIFACTS / "metrics" / "model_comparison.json").read_text(encoding="utf-8"))[predictor.name]["test"]
        r = outcomes.evaluate_outcomes(p, act, predictor.meta["thresholds"]["classification"], comp, expected_version=predictor.version)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        st.error(str(e) or "This file could not be read.")
        return
    m = r["metrics"]
    tiles([("Matched outcomes", f"{r['matched']:,}", f"Model {r['model_version']}"), ("Observed default rate", pct(m["observed_default_rate"]), f"Predicted {pct(m['mean_predicted_pd'])}"),
           ("ROC-AUC", f"{m['roc_auc']:.3f}", f"Test set {comp['roc_auc']:.3f}"), ("PR-AUC", f"{m['pr_auc']:.3f}", f"Test set {comp['pr_auc']:.3f}")])
    tiles([("Default recall", pct(m["recall"]), f"At a {pct(m['threshold'])} cut-off"), ("Brier score", f"{m['brier']:.4f}", f"Test set {comp['brier']:.4f}"),
           ("Calibration error", pct(m["ece"]), f"Test set {pct(comp['ece'])}"), ("Confusion matrix", f"{m['tp']:,} / {m['fp']:,} / {m['fn']:,} / {m['tn']:,}", "TP / FP / FN / TN")])
    t = r["calibration"]
    fig = go.Figure(go.Scatter(x=t["predicted"], y=t["observed"], mode="lines+markers", name="Observed", line_color=BLUE, marker_size=9))
    top = float(max(t["predicted"].max(), t["observed"].max())) * 1.1
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(dash="dot", color="#64748B"), name="Perfect calibration")
    fig.update_layout(title="Predicted against observed default rate", xaxis_title="Predicted", yaxis_title="Observed", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    figure(fig, "out_cal", 330)
    for x in r["signals"]:
        st.warning(x)
    st.info(r["recommendation"])
    for x in r["notes"]:
        st.caption(x)
