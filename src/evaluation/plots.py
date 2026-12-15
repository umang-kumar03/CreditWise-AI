"""Static charts for the README, docs and notebooks. The app draws its own interactive versions."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.features.schema import FEATURE_LABELS  # noqa: E402
from src.utils.config import ARTIFACTS  # noqa: E402

OUT = ARTIFACTS / "plots"
COLORS = {"CatBoost": "#0969DA", "LightGBM": "#0F766E", "XGBoost": "#D97706", "Logistic Regression": "#7C3AED",
          "Random Forest": "#DB2777", "Decision Tree": "#64748B"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#94A3B8",
                     "axes.labelcolor": "#334155", "xtick.color": "#475569", "ytick.color": "#475569", "axes.titlecolor": "#071D49",
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 130, "legend.frameon": False})


def _load(name):
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    comp, curves = _load("metrics/model_comparison.json"), _load("metrics/curves.json")
    selected = _load("metrics/selection.json")["selected"]
    order = sorted(comp, key=lambda m: -comp[m]["test"]["roc_auc"])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for m in order:
        kw = {"color": COLORS[m], "lw": 2.2 if m == selected else 1.2}
        ax[0].plot(curves[m]["fpr"], curves[m]["tpr"], label=f"{m} ({comp[m]['test']['roc_auc']:.3f})", **kw)
        ax[1].plot(curves[m]["recall"][:-3], curves[m]["precision"][:-3], label=f"{m} ({comp[m]['test']['pr_auc']:.3f})", **kw)
    ax[0].plot([0, 1], [0, 1], ":", color="#94A3B8")
    ax[1].axhline(comp[selected]["test"]["observed_default_rate"], ls=":", color="#94A3B8")
    ax[0].set(title="ROC curve, untouched test set", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].set(title="Precision-recall curve, untouched test set", xlabel="Recall", ylabel="Precision", ylim=(0.1, 0.7))
    for x in ax:
        x.legend(fontsize=8)
    _save(fig, "roc_pr_curves")

    cal = _load("metrics/calibration_curves.json")[selected]
    fig, x = plt.subplots(figsize=(5.4, 4.8))
    for k, c in (("uncalibrated", "#94A3B8"), ("calibrated", "#0969DA")):
        x.plot(cal[k]["predicted"], cal[k]["observed"], "o-", color=c, label=k.capitalize(), ms=5)
    top = max(cal["calibrated"]["observed"]) * 1.1
    x.plot([0, top], [0, top], ":", color="#475569")
    x.set(title=f"{selected} calibration, test set", xlabel="Predicted default probability", ylabel="Observed default rate")
    x.legend()
    _save(fig, "calibration_curve")

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    for x, m in zip(axes.flat, comp):
        t = comp[m]["test"]
        g = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
        x.imshow(g / g.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = g[i, j] / g[i].sum()
                x.text(j, i, f"{g[i, j]:,}\n{share:.0%}", ha="center", va="center", color="white" if share > .55 else "#071D49")
        x.set_xticks([0, 1], ["Repaid", "Default"])
        x.set_yticks([0, 1], ["Repaid", "Default"])
        x.set(title=m, xlabel="Predicted", ylabel="Actual")
    _save(fig, "confusion_matrices")

    sh = _load("metrics/shap_global.json")
    imp = pd.Series(sh["importance"]).iloc[::-1]
    fig, x = plt.subplots(figsize=(7, 6))
    x.barh([FEATURE_LABELS[f] for f in imp.index], imp.values, color="#0969DA", height=.65)
    x.set(title="Average effect on predicted risk (mean |SHAP|)", xlabel="Calibrated log-odds")
    _save(fig, "feature_importance")

    fig, x = plt.subplots(figsize=(7.6, 5.6))
    rng = np.random.default_rng(0)
    for i, b in enumerate(reversed(list(sh["beeswarm"].values()))):
        s, r = np.array(b["shap"]), np.array(b["rank"])
        x.scatter(s, i + rng.uniform(-.28, .28, len(s)), c=np.where(r < 0, .5, r), cmap="coolwarm" if r.max() >= 0 else "Greys", vmin=0, vmax=1, s=7, alpha=.75, lw=0)
    x.set_yticks(range(len(sh["beeswarm"])), [FEATURE_LABELS[f] for f in reversed(list(sh["beeswarm"]))])
    x.axvline(0, color="#64748B", lw=.8)
    x.set(title="SHAP summary: red = high feature value, blue = low, grey = category", xlabel="Effect on calibrated log-odds of default")
    _save(fig, "shap_summary")

    v = pd.read_csv(ARTIFACTS / "eda" / "sql" / "08_vintage_analysis.csv", parse_dates=["quarter"])
    fig, x = plt.subplots(figsize=(8, 4))
    for t, c in ((36, "#0969DA"), (60, "#D97706")):
        g = v[v["term_months"] == t] if "term_months" in v else v[v["term"] == t]
        x.plot(g["quarter"], g["default_rate_pct"], "o-", color=c, label=f"{t} months", ms=4)
    x.set(title="Charge-off rate by origination quarter", ylabel="Charge-off rate (%)", ylim=(0, None))
    x.legend()
    _save(fig, "vintage_default_rate")

    h, d = _load("eda/histograms.json"), _load("eda/default_by_decile.json")
    names = ["fico_score", "dti", "annual_inc", "loan_to_income", "revol_util", "principal_to_income"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for x, f in zip(axes.flat, names):
        x.plot(d[f]["x"], 100 * np.array(d[f]["rate"]), "o-", color="#0969DA", ms=4)
        x.set(title=FEATURE_LABELS[f], ylabel="Charge-off rate (%)", ylim=(0, None))
    _save(fig, "default_rate_by_feature")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for x, f in zip(axes.flat, ["annual_inc", "loan_amnt", "dti", "fico_score"]):
        e = np.array(h[f]["edges"])
        for k, c in (("repaid", "#16803C"), ("charged_off", "#DC2626")):
            x.stairs(h[f][k], e, color=c, label=k.replace("_", " ").capitalize(), lw=1.6)
        x.set(title=FEATURE_LABELS[f], yticks=[])
    axes[0, 0].legend()
    _save(fig, "distributions")
