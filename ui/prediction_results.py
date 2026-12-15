"""Result card, key drivers and the sections below them for one applicant."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explainability import shap_engine
from src.features.schema import FEATURE_LABELS
from src.finance.engine import Assumptions, amortization_schedule
from src.inference.predictor import Predictor
from src.policies.engine import ELIGIBLE, NOT_ELIGIBLE, Policy
from ui import reports, what_if
from ui.components import figure, icon, lazy, pct, tiles, usd
from ui.theme import AMBER_TEXT, GREEN, GREY, RED, RISK_COLOR

PILL = {"Low": ("#E2F6E5", "#0B5A22", "check"), "Medium": ("#FFF1DA", AMBER_TEXT, "alert"), "High": ("#FDE6E6", "#B01C1C", "cross"),
        "Not scored": ("#EEF2F7", GREY, "alert")}
MESSAGE = {"Low": "The applicant is likely to repay the loan", "Medium": "Repayment is likely but not certain",
           "High": "Default risk is above the average for past loans"}


def render(predictor: Predictor, row: pd.DataFrame, a: Assumptions, policy: Policy) -> None:
    r = row.iloc[0]
    d = shap_engine.drivers(predictor, row)[0]
    average = predictor.meta["thresholds"]["validation_default_rate"]
    why = shap_engine.plain_language(d, r["predicted_pd"], average)
    with st.container(key="card_result"):
        _summary(predictor, r, a, policy)
        _why(d, why)
    _sections(predictor, row, a, policy, d, why)


def _summary(predictor, r, a, policy) -> None:
    risk, p = r["risk_category"], r["predicted_pd"]
    bg, fg, ic = PILL[risk]
    st.html(f"""<div class="cw-res"><div><h3>Prediction Result</h3>
    <span class="cw-pill" style="background:{bg};color:{fg}">{icon(ic, 40, fg)}{risk} Risk</span>
    <p>{MESSAGE[risk]} (repayment probability: {pct(r['repayment_probability'])}).</p></div><div class="bar"></div>
    <div><div class="lab">Default Probability</div><div class="big" style="color:{'#0B62D6' if risk == 'Low' else fg}">{pct(p)}</div>
    <div class="cw-track" role="progressbar" aria-valuenow="{100 * p:.1f}" aria-valuemin="0" aria-valuemax="100" aria-label="Default probability">
    <i style="width:{max(100 * p, 1):.1f}%;background:{'#0B7BF3' if risk == 'Low' else RISK_COLOR[risk]}"></i></div></div></div>
    <div class="cw-grid c3">
    <div class="cw-kpi"><div class="cw-ic">{icon('shield', 38)}</div><div><small>Credit Risk</small><b>{risk}</b></div></div>
    <div class="cw-kpi"><div class="cw-ic">{icon('bars', 38)}</div><div><small>Estimated Repayment Probability</small><b>{pct(r['repayment_probability'])}</b></div></div>
    <div class="cw-kpi"><div class="cw-ic">{icon('chip', 38)}</div><div><small>Model</small><b>{escape(predictor.name)} (with SHAP)</b></div></div></div>
    <div class="cw-grid c4">
    <div class="cw-tile"><small>Expected Credit Loss</small><b>{usd(r['expected_credit_loss'])}</b><em>{pct(p)} &times; {pct(r['lgd'])} &times; {usd(r['ead'])}</em></div>
    <div class="cw-tile"><small>Expected Profit</small><b style="color:{GREEN if r['expected_profit'] >= 0 else RED}">{usd(r['expected_profit'])}</b><em>Over the contract, at {r['interest_rate_pct']:.2f}% interest</em></div>
    <div class="cw-tile"><small>Monthly Installment</small><b>{usd(r['installment'], 2)}</b><em>{r['term']:.0f} payments</em></div>
    <div class="cw-tile"><small>Break-even Default Probability</small><b>{pct(r['breakeven_pd'])}</b><em>Above this, the loan loses money on average</em></div></div>""")
    status = r["policy_status"]
    color = GREEN if status == ELIGIBLE else RED if status == NOT_ELIGIBLE else AMBER_TEXT
    reason = f" Reason: {escape(r['policy_reason'])}." if r["policy_reason"] else ""
    quality = f"Training medians replaced: {escape(r['imputed'].lower())}." if r["imputed"] else "All values provided."
    unusual = f" Unusual for the training data: {escape(r['unusual_values'])}." if r["unusual_values"] else ""
    review = "Yes" if status not in (ELIGIBLE, NOT_ELIGIBLE) else "No"
    st.html(f"""<div class="cw-status" style="border-color:{color}55;border-left:5px solid {color}"><b style="color:{color}">{status}</b>
    ({escape(policy.name)} policy).{reason}<br>Manual review needed: <strong>{review}</strong>. Data quality: {quality}{unusual}
    <br><span class="cw-note">Model version {escape(r['model_version'])}. Decision support only: a qualified person makes the final decision.</span></div>""")


def _why(d: dict, why: str) -> None:
    def items(xs, word):
        return "".join(f"<li>{escape(x['label'])}: {escape(x['value'])}</li>" for x in xs) or f"<li>No strong {word} factors</li>"
    st.html(f"""<div class="cw-why">{icon('bulb', 38)}<div style="flex:1"><h3>Key Drivers (Why?)</h3><p>{escape(why)}</p>
    <div class="cw-drv"><div><b style="color:#B01C1C">Raising risk</b><ul>{items(d['increasing'], 'risk-raising')}</ul></div>
    <div><b style="color:#0B5A22">Lowering risk</b><ul>{items(d['reducing'], 'risk-lowering')}</ul></div></div></div></div>""")


def _sections(predictor, row, a, policy, d, why) -> None:
    r = row.iloc[0]
    if (e := lazy("Detailed SHAP Explanation", "ind_shap")).open:
        with e:
            _shap(predictor, row)
    if (e := lazy("What-If Analysis", "ind_whatif")).open:
        with e:
            what_if.render(predictor, r, a, policy)
    if (e := lazy("Interest Rate Scenario Analysis", "ind_rates")).open:
        with e:
            what_if.rates(r, a)
    if (e := lazy("Detailed Financial Assessment", "ind_fin")).open:
        with e:
            _finance(r, a)
    if (e := lazy("Download Assessment Report", "ind_report")).open:
        with e:
            reports.individual(predictor, r, d, why, a)


def _shap(predictor, row) -> None:
    c, base = shap_engine.explain(predictor, row)
    s = c.iloc[0].sort_values(key=abs, ascending=False)
    vals = predictor.features(row).iloc[0].copy()
    vals["fico_score"] = row["fico_score"].iloc[0]
    top, rest = s.head(10), s.iloc[10:].sum()
    names = [f"{FEATURE_LABELS[f]}: {shap_engine.value_text(f, vals[f])}" for f in top.index] + [f"{len(s) - 10} other features"]
    fig = go.Figure(go.Waterfall(orientation="h", y=["Average applicant", *names, "This applicant"], x=[base[0], *top, rest, 0],
                                 measure=["absolute", *["relative"] * 11, "total"], increasing_marker_color=RED, decreasing_marker_color=GREEN,
                                 totals_marker_color="#0969DA", connector_line_color="#B6C6DA",
                                 text=[f"{base[0]:.2f}", *[f"{v:+.2f}" for v in [*top, rest]], f"{base[0] + s.sum():.2f}"], textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="How each feature moves the estimate")
    figure(fig, "shap_waterfall", 470, legend=False)
    unit = shap_engine.scale(predictor)[2]
    st.caption(f"SHAP values are in {unit}, not percentage points. They start at the model's average and add up to this applicant's value, "
               f"which converts to {pct(row['predicted_pd'].iloc[0])}. They describe how the model works, not what causes default.")


def _finance(r, a: Assumptions) -> None:
    steps = [("Expected interest income", r["expected_interest_income"]), ("Expected credit loss", -r["expected_credit_loss"]),
             ("Funding cost", -r["funding_cost"]), ("Operating cost", -r["operating_cost"])]
    fig = go.Figure(go.Waterfall(x=[s[0] for s in steps] + ["Expected profit"], y=[s[1] for s in steps] + [0], measure=["relative"] * 4 + ["total"],
                                 increasing_marker_color=GREEN, decreasing_marker_color=RED, totals_marker_color="#0969DA", connector_line_color="#B6C6DA",
                                 text=[usd(s[1]) for s in steps] + [usd(r["expected_profit"])], textposition="outside", cliponaxis=False))
    fig.update_layout(title="From interest to expected profit (USD)")
    figure(fig, "fin_waterfall", 340, legend=False)
    P, n, rate = r["loan_amnt"], int(r["term"]), r["interest_rate_pct"]
    s = amortization_schedule(P, rate, n)
    tiles([("Contract interest", usd(s["interest"].sum()), "If every payment is made on schedule"),
           ("Expected interest", usd(r["expected_interest_income"]), "After early repayment and default"),
           ("Loan to income", pct(P / r["annual_inc"]), "Of annual income"),
           ("Installment to income", pct(r["installment"] / (r["annual_inc"] / 12)), "Of monthly income")])
    st.dataframe(s, hide_index=True, height=230, key="amort", column_config={
        "month": "Month", **{c: st.column_config.NumberColumn(c.replace("_", " ").capitalize(), format="$%,.2f") for c in s.columns[1:]}})
    st.caption("Expected loss is PD x LGD x EAD with exposure set to the stated share of the original loan. This is a simplified estimate, "
               "not a regulatory expected credit loss calculation.")
