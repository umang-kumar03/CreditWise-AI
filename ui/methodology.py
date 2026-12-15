"""Technical sections at the bottom of the page. All figures come from saved artifacts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import sql
from src.features.schema import FEATURE_LABELS
from src.utils.config import ARTIFACTS, ROOT
from src.utils.experiments import load_experiments
from ui import monitoring
from ui.components import bars, figure, lazy, pct, section, tiles
from ui.theme import AMBER, BLUE, GREEN, GREY, RED

MODEL_COLOR = {"CatBoost": BLUE, "LightGBM": "#0F766E", "XGBoost": AMBER, "Logistic Regression": "#7C3AED", "Random Forest": "#DB2777", "Decision Tree": GREY}
N = st.column_config.NumberColumn


@st.cache_data(show_spinner=False)
def _json(name: str):
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / name)


def render(predictor) -> None:
    section("Technical Information")
    parts = [("Dataset Information", "dataset", _dataset), ("SQL and Exploratory Data Analysis", "eda", _eda), ("ML Model Training and Comparison", "models", _models),
             ("Model Evaluation", "eval", _evaluation), ("Probability Calibration", "calib", _calibration), ("Explainable AI", "xai", _xai),
             ("Fairness Evaluation", "fair", _fairness), ("Experiment History", "exp", _experiments),
             ("Model Monitoring and Actual Outcomes", "outcomes", lambda: monitoring.outcome_section(predictor)), ("Power BI Integration", "pbi", _powerbi),
             ("About and Methodology", "about", _about)]
    for label, key, fn in parts:
        if (e := lazy(label, f"tech_{key}")).open:
            with e:
                if predictor is None:
                    st.info("Train the model to see this section.")
                    continue
                fn()


def _dataset() -> None:
    m, info = _json("metadata/dataset_manifest.json"), _json("metadata/dataset_manifest.json")["ingestion"]
    tiles([("Accepted loans", f"{m['loans']:,}", f"Issued {m['issue_range'][0][:7]} to {m['issue_range'][1][:7]}"), ("Modeling cohort", f"{m['cohort_rows']:,}", "Resolved and fully mature"),
           ("Training loans", f"{next(s['loans'] for s in m['splits'] if s['split'] == 'train'):,}"), ("Test loans", f"{next(s['loans'] for s in m['splits'] if s['split'] == 'test'):,}")])
    t = pd.DataFrame(m["splits"])
    t["split"] = t["split"].map({"train": "Training", "valid": "Validation", "calib": "Calibration", "test": "Test", "oot36": "Later window (36-month only)"})
    for c in ("first_issue", "last_issue"):
        t[c] = t[c].str[:7]
    st.dataframe(t, hide_index=True, key="split_table", column_config={"split": "Window", "first_issue": "First month", "last_issue": "Last month", "loans": N("Loans", format="localized"),
                 "defaults": N("Charged off", format="localized"), "default_rate": N("Charge-off rate", format="percent"), "share_60m": N("60-month share", format="percent")})
    if info["source"] == "public_git_extracts":
        a, b = info["agreement_with_151_column_sample"], info["agreement_with_independent_36m_extract"]
        st.markdown(f"**Source.** {m['dataset']} (`{m['kaggle_id']}`). Kaggle was not reachable when this version was built, so the loans were rebuilt from public Git copies of the same file. "
                    f"{info['matched_resolved_loans']:,} of {info['resolved_loans_2012_2016']:,} resolved 2012-2016 loans matched one to one. Outcome and feature values agreed on all "
                    f"{a['loans_compared']:,} and {b['loans_compared']:,} loans shared with two independent copies.")
    st.markdown("**Outcome.** Charged Off is 1 and Fully Paid is 0. Current, late and grace-period loans are excluded. Only vintages old enough to have finished are used, so quickly resolved loans "
                "do not distort the default rate. The estimate covers the whole contract. It is not a 12-month or regulatory PD.")


def _eda() -> None:
    titles = {f.stem: sql.title(f) for f in sql.sql_files()}
    a, b = st.tabs(["SQL analysis", "Feature charts"])
    with a:
        k = st.selectbox("Query", list(titles), index=1, format_func=titles.get, key="k_sql", persist_state="session")
        st.dataframe(_csv(f"eda/sql/{k}.csv"), hide_index=True, height=300, key="sql_table")
        st.code((ROOT / "sql" / f"{k}.sql").read_text(encoding="utf-8"), language="sql")
    with b:
        d, h, cat = _json("eda/default_by_decile.json"), _json("eda/histograms.json"), _json("eda/categories.json")
        f = st.selectbox("Feature", [*d, "purpose", "home_ownership"], format_func=FEATURE_LABELS.get, key="k_eda", persist_state="session")
        if f in cat:
            t = pd.DataFrame(cat[f]).sort_values("mean", ascending=False)
            bars(t[f].str.replace("_", " ").str.capitalize(), 100 * t["mean"], "Charge-off rate (%)", "eda_cat", fmt=".1f", horizontal=True, height=max(240, 32 * len(t) + 70))
        else:
            c = st.columns(2, gap="medium")
            with c[0]:
                fig = go.Figure(go.Scatter(x=d[f]["x"], y=d[f]["rate"], mode="lines+markers", line_color=BLUE))
                fig.update_layout(title="Charge-off rate by decile", yaxis_tickformat=".0%", yaxis_rangemode="tozero", xaxis_title=FEATURE_LABELS[f])
                figure(fig, "eda_rate", 320, legend=False)
            if f in h:
                with c[1]:
                    fig = go.Figure()
                    x = (np.array(h[f]["edges"][:-1]) + np.array(h[f]["edges"][1:])) / 2
                    for k, col in (("repaid", GREEN), ("charged_off", RED)):
                        fig.add_scatter(x=x, y=h[f][k], mode="lines", line=dict(color=col, shape="hvh"), name=k.replace("_", " ").capitalize())
                    fig.update_layout(title="Distribution by outcome", yaxis_showticklabels=False, xaxis_title=FEATURE_LABELS[f])
                    figure(fig, "eda_hist", 320)
        st.markdown("**Feature screening on training loans**")
        st.dataframe(_csv("eda/feature_screening.csv").assign(feature=lambda t: t["feature"].map(FEATURE_LABELS)), hide_index=True, height=260, key="iv_table",
                     column_config={"feature": "Feature", "information_value": "Information value", "univariate_auc": "AUC alone", "direction": "Direction", "missing_pct": N("Missing", format="%.1f%%")})
        st.caption("These are descriptive relationships in historical loans, not causes.")


METRICS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "ks": "KS", "gini": "Gini", "recall": "Default recall", "precision": "Precision", "f1": "F1", "specificity": "Specificity",
           "accuracy": "Accuracy", "brier": "Brier", "log_loss": "Log loss", "ece": "Calibration error"}


def _metric_table(window: str, key: str) -> None:
    c = _json("metrics/model_comparison.json")
    t = pd.DataFrame([{"Model": m, **{lab: v[window][k] for k, lab in METRICS.items()}, "Train (s)": v["training_time_s"], "Score (µs/row)": v["inference_us_per_row"]} for m, v in c.items()])
    st.dataframe(t.sort_values("ROC-AUC", ascending=False), hide_index=True, key=key, column_config={lab: N(format="%.4f") for lab in METRICS.values()})


def _models() -> None:
    s = _json("metrics/selection.json")
    st.markdown(f"**{s['selected']}** was selected on validation data before the test set was opened. Each model was tuned with a random search on time-ordered folds.")
    st.markdown("**Validation results, July to September 2013**")
    _metric_table("valid", "val_table")
    t = pd.DataFrame(s["scores"]).T
    total = t.pop("total")
    names = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall_top20": "Defaults in riskiest 20%", "calibrated_brier": "Calibrated Brier", "expected_profit": "Simulated profit", "stability": "Stability",
             "latency": "Speed", "explainability": "Explainability"}
    fig = go.Figure()
    for c, col in zip(t, [BLUE, "#4A9BEA", "#0F766E", "#54B3A7", AMBER, "#7C3AED", GREY, "#B6C2D2"]):
        fig.add_bar(y=t.index, x=t[c], name=names[c], orientation="h", marker_color=col, customdata=total, hovertemplate="%{y}: %{x:.3f}<extra>" + names[c] + "</extra>")
    fig.update_layout(barmode="stack", title="Weighted selection score (maximum 1)")
    figure(fig, "sel_chart", 380)
    top = total.sort_values(ascending=False)
    st.markdown(f"The race was close. {top.index[0]} scored {top.iloc[0]:.3f}, {top.index[1]} {top.iloc[1]:.3f} and {top.index[2]} {top.iloc[2]:.3f}. The boosted models and Logistic Regression rank applicants "
                "almost equally well, which suggests that the application data, not the algorithm, limits performance.")
    st.markdown("**Class imbalance**")
    st.dataframe(_csv("metrics/class_imbalance.csv"), hide_index=True, key="imb_table", column_config={"model": "Model", "variant": "Training", "roc_auc": N("ROC-AUC", format="%.4f"), "pr_auc": N("PR-AUC", format="%.4f"),
                 "recall_at_0.5": N("Recall at 50%", format="percent"), "precision_at_0.5": N("Precision at 50%", format="percent"), "brier": N("Brier", format="%.4f"), "mean_predicted_pd": N("Mean predicted PD", format="percent"),
                 "observed_default_rate": N("Observed rate", format="percent")})
    st.caption("Class weights raise recall at a 50% cut-off but roughly triple the predicted probabilities and leave ranking unchanged. Because expected loss needs true probabilities, the models are unweighted and the "
               "decision cut-off is moved instead.")


def _evaluation() -> None:
    sel, ci = _json("metrics/selection.json")["selected"], _json("metrics/test_confidence_intervals.json")
    w = st.radio("Evaluation window", ["test", "oot36"], horizontal=True, key="k_eval_w", persist_state="session", format_func={"test": "Test set: Jan-Feb 2014", "oot36": "Later window: Mar 2014-Dec 2015, 36-month loans"}.get)
    _metric_table(w, "test_table")
    if w == "oot36":
        e = _json("metrics/model_comparison.json")[sel]["oot36"]
        st.markdown(f"On later loans the model predicted {pct(e['mean_predicted_pd'])} and {pct(e['observed_default_rate'])} defaulted. It still ranks applicants, but it underestimates risk as lending grew. "
                    "This is why the app monitors outcomes and recommends recalibration.")
    else:
        st.markdown(f"95% intervals for {sel}: ROC-AUC {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}, PR-AUC {ci['pr_auc'][0]:.3f} to {ci['pr_auc'][1]:.3f}, KS {ci['ks'][0]:.3f} to {ci['ks'][1]:.3f}.")
    st.markdown("**Curves on the test set**")
    cv = _json("metrics/curves.json")
    c = st.columns(2, gap="medium")
    for col, x, y, title in ((c[0], "fpr", "tpr", "ROC curve"), (c[1], "recall", "precision", "Precision-recall curve")):
        fig = go.Figure()
        for m, v in cv.items():
            cut = slice(None) if x == "fpr" else slice(None, -4)
            fig.add_scatter(x=v[x][cut], y=v[y][cut], mode="lines", name=m, line=dict(color=MODEL_COLOR[m], width=2.6 if m == sel else 1.3))
        if x == "fpr":
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#94A3B8"), showlegend=False)
        fig.update_layout(title=title, xaxis_title="False positive rate" if x == "fpr" else "Recall", yaxis_title="True positive rate" if x == "fpr" else "Precision")
        with col:
            figure(fig, f"curve_{x}", 400)
    m = st.selectbox("Confusion matrix and thresholds for", list(cv), index=list(cv).index(sel), key="k_cm", persist_state="session")
    t = _json("metrics/model_comparison.json")[m]["test"]
    c = st.columns(2, gap="medium")
    with c[0]:
        z = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
        fig = go.Figure(go.Heatmap(z=z / z.sum(1, keepdims=True), x=["Predicted repaid", "Predicted default"], y=["Actually repaid", "Actually defaulted"], colorscale=[[0, "#F1F7FE"], [1, "#5FA4EC"]], zmin=0, zmax=1,
                                   showscale=False, text=[[f"{v:,}" for v in r] for r in z], texttemplate="%{text}", textfont=dict(size=18, color="#03114A")))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=f"Test set, cut-off {pct(t['threshold'])}")
        figure(fig, "cm", 330, legend=False)
    with c[1]:
        h = pd.DataFrame(_json("metrics/threshold_analysis.json")[m])
        fig = go.Figure()
        for k, col in (("recall", RED), ("precision", BLUE), ("specificity", GREEN)):
            fig.add_scatter(x=h["threshold"], y=h[k], name=k.capitalize(), mode="lines", line_color=col)
        fig.update_layout(title="Effect of the cut-off (validation)", xaxis_title="Cut-off", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        figure(fig, "thr", 330)
    ab = _json("metrics/ablation_interest_rate.json")
    st.caption(f"Lending Club's own interest rate would raise test ROC-AUC from {ab['without_rate']['roc_auc']:.3f} to {ab['with_rate']['roc_auc']:.3f} (LightGBM, same settings). It is left out because it already "
               "contains the lender's risk decision and would not exist before pricing.")


def _calibration() -> None:
    sel, md = _json("metrics/selection.json")["selected"], _json("metadata/model_metadata.json")
    cur, comp = _json("metrics/calibration_curves.json"), _json("metrics/model_comparison.json")
    m = st.selectbox("Model", list(cur), index=list(cur).index(sel), key="k_cal", persist_state="session")
    c = st.columns([1.1, 1], gap="medium")
    with c[0]:
        fig = go.Figure()
        for k, col in (("uncalibrated", "#9AA9BD"), ("calibrated", BLUE)):
            fig.add_scatter(x=cur[m][k]["predicted"], y=cur[m][k]["observed"], mode="lines+markers", name=k.capitalize(), line_color=col)
        top = max(cur[m]["calibrated"]["observed"]) * 1.1
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect", line=dict(dash="dot", color="#64748B"))
        fig.update_layout(title="Test set, ten equal groups", xaxis_title="Predicted", yaxis_title="Observed", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        figure(fig, "cal_curve", 380)
    with c[1]:
        a, b = comp[m]["test"], comp[m]["test_uncalibrated"]
        st.dataframe(pd.DataFrame({"Test metric": ["Brier score", "Log loss", "Calibration error", "Mean predicted PD"], "Before": [b["brier"], b["log_loss"], b["ece"], b["mean_predicted_pd"]],
                                   "After": [a["brier"], a["log_loss"], a["ece"], a["mean_predicted_pd"]]}), hide_index=True, key="cal_ba", column_config={k: N(format="%.4f") for k in ("Before", "After")})
        st.markdown(f"Observed default rate: {pct(a['observed_default_rate'])}. The production model uses **{md['calibration_method']}** calibration"
                    + (f": logit(PD) = {md['calibrator']['a']:.3f} × logit(p) + {md['calibrator']['b']:.3f}." if md["calibrator"] else "."))
    st.markdown("**Method comparison on December 2013 loans**")
    st.dataframe(_csv("metrics/calibration_comparison.csv"), hide_index=True, height=250, key="cal_table", column_config={"model": "Model", "method": "Method", "brier": N("Brier", format="%.4f"), "log_loss": N("Log loss", format="%.4f"),
                 "ece": N("Calibration error", format="%.4f"), "roc_auc": N("ROC-AUC", format="%.4f"), "mean_predicted_pd": N("Mean PD", format="percent"), "observed_default_rate": N("Observed", format="percent")})


def _xai() -> None:
    s = _json("metrics/shap_global.json")
    imp = pd.Series(s["importance"])
    c = st.columns(2, gap="medium")
    with c[0]:
        bars([FEATURE_LABELS[f] for f in imp.index[:14]], imp.values[:14], "Average effect on risk (mean |SHAP|)", "imp", fmt=".3f", horizontal=True, height=500)
    with c[1]:
        fig, rng = go.Figure(), np.random.default_rng(0)
        order = list(s["beeswarm"])
        for i, f in enumerate(order):
            b, r = s["beeswarm"][f]["shap"], np.array(s["beeswarm"][f]["rank"])
            fig.add_scattergl(x=b, y=i + rng.uniform(-.3, .3, len(b)), mode="markers", hoverinfo="skip", showlegend=False,
                              marker=dict(size=4, color=np.where(r < 0, .5, r), colorscale=[[0, "#2F7FE0"], [.5, "#C7CED8"], [1, "#DC2626"]], cmin=0, cmax=1, opacity=.75))
        fig.update_yaxes(tickvals=list(range(len(order))), ticktext=[FEATURE_LABELS[f] for f in order], autorange="reversed")
        fig.update_layout(title="SHAP summary: red is a high value, blue a low value", xaxis_title="Effect on log-odds of default")
        figure(fig, "bees", 500, legend=False)
    st.caption(f"Exact TreeSHAP on {s['rows']:,} loans from {s['window']}. Values are in calibrated log-odds: the model's own log-odds multiplied by the calibration slope. Related features such as loan amount and "
               "loan-to-income share credit, so read them together.")


def _fairness() -> None:
    t = _csv("metrics/fairness.csv")
    st.markdown("The data holds no race, gender, age or other protected characteristic, so fairness across those groups **cannot be tested**. None is used by the model. "
                "The table checks the groups that can be measured, on the test set with the Balanced cut-off.")
    st.dataframe(t, hide_index=True, key="fair_table", column_config={"group": "Group", "segment": "Segment", "loans": N("Loans", format="localized"), "observed_default_rate": N("Observed rate", format="percent"),
                 "mean_predicted_pd": N("Predicted", format="percent"), "calibration_gap_pts": N("Gap (pts)", format="%.1f"), "roc_auc": N("ROC-AUC", format="%.3f"), "approval_rate": N("Approval rate", format="percent"),
                 "good_borrowers_declined": N("Repayers declined", format="percent"), "approval_ratio_to_highest": N("Ratio to highest", format="%.2f")})
    low = t[(t["group"] == "Income group")].sort_values("approval_rate").iloc[0]
    st.warning(f"Applicants earning {low['segment'][0].lower() + low['segment'][1:]} are approved at {low['approval_ratio_to_highest']:.0%} of the rate of the highest group, and {pct(low['good_borrowers_declined'], 0)} of those who "
               "went on to repay would have been declined. Income can act as a stand-in for protected characteristics. A real lender must review this with demographic data and legal advice.")


def _experiments() -> None:
    e = load_experiments()
    if e.empty:
        st.info("No experiments recorded.")
        return
    tm = e["metrics"].map(lambda s: json.loads(s)["test"])
    st.dataframe(pd.DataFrame({"Experiment": e["experiment_id"], "Model": e["model_name"], "Selected": e["selected"].astype(bool), "Trained": e["training_date"], "Train rows": e["train_records"], "Test rows": e["test_records"],
                               "Test ROC-AUC": tm.map(lambda m: m["roc_auc"]), "Test Brier": tm.map(lambda m: m["brier"]), "Calibration": e["calibration_method"], "Fit (s)": e["training_time_s"],
                               "Hyperparameters": e["hyperparameters"], "Seed": e["random_seed"], "Artifact": e["artifact_location"], "Cohort fingerprint": e["dataset_fingerprint"].str[:12]}),
                 hide_index=True, key="exp_table", column_config={"Test ROC-AUC": N(format="%.4f"), "Test Brier": N(format="%.4f")})
    st.download_button("Download full history (CSV)", e.to_csv(index=False), "experiments.csv", "text/csv", on_click="ignore", key="dl_exp")


def _powerbi() -> None:
    st.markdown("The `powerbi/` folder holds ready-to-load CSV tables, DAX measures, the table relationships and step-by-step build instructions. Tables for your own batch are under "
                "**Management Reports** after an analysis. No `.pbix` file is included, because Power BI Desktop is needed to create and check one.")
    st.code((ROOT / "powerbi" / "measures.dax").read_text(encoding="utf-8"), language="sql")


def _about() -> None:
    v = _json("metadata/model_metadata.json")
    a = _json("metadata/financial_assumptions.json")
    if _json("metadata/dataset_manifest.json")["ingestion"]["source"] == "public_git_extracts":
        st.info(f"Provisional model {v['model_version']} uses reconstructed US Lending Club extracts. "
                "The original Kaggle file has not been verified.")
    st.caption("Retrospective evaluation by issue month. Final outcomes may have become known after the historical training cutoff.")
    st.markdown(f"""
**What it does.** A model estimates the probability that a loan is charged off. A separate financial engine turns that probability into expected loss and profit, a policy engine recommends an action, and an optimizer
chooses loans within a limited budget.

**Expected credit loss** = PD × LGD × EAD.
**Expected profit** = expected interest − expected credit loss − funding cost − operating cost, over the full contract.

**Measured assumptions.** On mature Lending Club loans, charged-off borrowers lost {a['lgd_pct']['36']}% (36 months) and {a['lgd_pct']['60']}% (60 months) of principal after recoveries. Repaid loans earned
{a['phi_repaid']['36']:.0%} and {a['phi_repaid']['60']:.0%} of contractual interest because many borrowers repay early. Funding and operating costs are assumptions you can change.

**Limits**
- The training data is US loans from 2012 and 2013. It is not validated for Indian or other borrowers, and converting currency does not change that.
- Lending Club had already approved every loan, so the outcome of rejected applicants is unknown.
- What-If results show how the model responds. They are not causal effects.
- Stress scenarios are hypothetical. Past performance does not guarantee future performance.
- This is an educational prototype with no regulatory approval. Real lending needs validation, governance and human oversight.

Model version `{v['model_version']}`, {v['calibration_method']} calibration, {len(v['features'])} features from {len(v['inputs'])} inputs.
""")
