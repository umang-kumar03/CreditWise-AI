"""Exploratory analysis of the modeling cohort, saved as small JSON and CSV files."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.features.engineering import build_features, clean_inputs
from src.features.schema import CATEGORICAL, MODEL_FEATURES, MODEL_INPUTS, NUMERIC_FEATURES
from src.utils.config import ARTIFACTS

OUT = ARTIFACTS / "eda"


def information_value(x: pd.Series, y: np.ndarray, bins: int = 10) -> float:
    """IV = sum((share of good - share of bad) * ln(share of good / share of bad)) over bins."""
    if x.dtype == object:
        b = x.fillna("missing")
    elif x.nunique() <= 12:
        b = x.astype(object).where(x.notna(), "missing").astype(str)
    else:
        r = pd.qcut(x, bins, duplicates="drop")
        if r.cat.categories.size < 4:                       # heavy ties: use value groups instead of quantiles
            r = pd.cut(x, [-np.inf, 0, 1, 2, np.inf])
        b = r.cat.add_categories("missing").fillna("missing")
    t = pd.crosstab(b, y) + 0.5
    good, bad = t[0] / t[0].sum(), t[1] / t[1].sum()
    return float(((good - bad) * np.log(good / bad)).sum())


def run(df: pd.DataFrame) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    F = build_features(clean_inputs(df[MODEL_INPUTS]))
    y = df["target"].to_numpy()
    num = F[NUMERIC_FEATURES]
    summary = {
        "rows": len(df), "columns": len(MODEL_INPUTS), "default_rate": float(y.mean()),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "duplicate_rows_ignoring_id": int(df.drop(columns=["id"]).duplicated().sum()),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "invalid_values": {"dti_negative": int((df["dti"] < 0).sum()), "dti_over_100": int((df["dti"] > 100).sum()),
                           "revol_util_over_100": int((df["revol_util"] > 100).sum()),
                           "income_over_1m": int((df["annual_inc"] > 1e6).sum()),
                           "open_acc_above_total": int((df["open_acc"] > df["total_acc"]).sum())},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    d = num.describe(percentiles=[.01, .25, .5, .75, .99]).T
    iqr = d["75%"] - d["25%"]
    d["outlier_pct"] = [100 * float(((num[c] < d.loc[c, "25%"] - 3 * iqr[c]) | (num[c] > d.loc[c, "75%"] + 3 * iqr[c])).mean())
                        for c in num]
    d["missing_pct"] = 100 * num.isna().mean()
    d.reset_index(names="feature").round(4).to_csv(OUT / "numeric_summary.csv", index=False)
    num.sample(min(100_000, len(num)), random_state=0).corr("spearman").round(3).to_csv(OUT / "correlation.csv")

    # Feature screening uses the training window only.
    tr = (df["split"] == "train").to_numpy()
    Ft, yt = F[tr], y[tr]
    cand = Ft[MODEL_FEATURES]
    rows = []
    for c in cand:
        x = cand[c]
        auc = np.nan if x.dtype == object else roc_auc_score(yt, x.fillna(x.median()))
        rows.append({"feature": c, "information_value": information_value(x, yt),
                     "univariate_auc": auc if np.isnan(auc) else max(auc, 1 - auc),
                     "direction": "" if np.isnan(auc) else ("higher = riskier" if auc > .5 else "higher = safer"),
                     "missing_pct": 100 * float(x.isna().mean())})
    (pd.DataFrame(rows).sort_values("information_value", ascending=False).round(4)
     .to_csv(OUT / "feature_screening.csv", index=False))

    hist = {}
    for c in ["annual_inc", "loan_amnt", "dti", "fico_score", "revol_util", "credit_history_months", "loan_to_income"]:
        x = num[c].dropna()
        lo, hi = x.quantile([.005, .99])
        e = np.linspace(lo, hi, 31)
        k = y[x.index.to_numpy()]
        hist[c] = {"edges": e.tolist(), "repaid": np.histogram(x[k == 0], e, density=True)[0].tolist(),
                   "charged_off": np.histogram(x[k == 1], e, density=True)[0].tolist()}
    (OUT / "histograms.json").write_text(json.dumps(hist))
    by = {}
    for c in ["fico_score", "dti", "annual_inc", "revol_util", "loan_to_income", "principal_to_income"]:
        b = pd.qcut(num[c], 10, duplicates="drop")
        t = pd.DataFrame({"b": b, "x": num[c], "y": y}).groupby("b", observed=True).agg(x=("x", "mean"), rate=("y", "mean"), n=("y", "size"))
        by[c] = t.to_dict("list")
    (OUT / "default_by_decile.json").write_text(json.dumps(by))
    cats = {c: df.assign(**{c: F[c]}).groupby(c)["target"].agg(["mean", "size"]).reset_index().to_dict("list") for c in CATEGORICAL}
    (OUT / "categories.json").write_text(json.dumps(cats))
    return summary
