"""Exact TreeSHAP for the production model, in log-odds of default.

The contributions explain the underlying model's log-odds. With sigmoid calibration the calibrated log-odds are
a * raw + b, so multiplying by `a` gives contributions that add up exactly to the calibrated log-odds shown in
the app. With isotonic calibration that is not possible, and the text says so.
Random Forest and Decision Tree explain probabilities, so their values are rescaled per applicant to log-odds.
One-hot columns are summed back to the feature the user entered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.calibration.calibrators import logit
from src.features.engineering import clean_inputs
from src.features.schema import CATEGORICAL, FEATURE_LABELS, MODEL_FEATURES
from src.inference.predictor import Predictor
from src.preprocessing.pipeline import parent_feature


def _raw_shap(predictor: Predictor, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values and base value per row, in log-odds, from each library's own exact TreeSHAP."""
    key, m = predictor.meta["model_key"], predictor.model
    if key == "catboost":
        from catboost import Pool
        s = m.get_feature_importance(Pool(Z), type="ShapValues")
    elif key == "lightgbm":
        s = m.predict_proba(Z, pred_contrib=True)
    elif key == "xgboost":
        import xgboost as xgb
        s = m.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)
    elif key == "logistic_regression":                      # inputs are standardized, so the mean is zero
        s = np.column_stack([Z * m.coef_[0], np.full(len(Z), m.intercept_[0])])
    else:                                                   # sklearn trees: needs the shap package (requirements-train.txt)
        import shap
        e = shap.TreeExplainer(m)
        v, b = np.asarray(e.shap_values(Z))[..., 1], float(np.ravel(e.expected_value)[1])
        p = m.predict_proba(Z)[:, 1]
        # These values add up in probability. Rescale each row by one factor so they add up in log-odds instead.
        gap = p - b
        k = np.where(np.abs(gap) > 1e-9, (logit(p) - logit(b)) / np.where(np.abs(gap) > 1e-9, gap, 1), 1 / (b * (1 - b)))
        s = np.column_stack([v * k[:, None], np.full(len(Z), logit(b))])
    s = np.asarray(s, float)
    return s[:, :-1], s[:, -1]


def scale(predictor: Predictor) -> tuple[float, float, str]:
    c = predictor.calibrator
    if c.method == "sigmoid":
        return c.a_, c.b_, "calibrated log-odds"
    return 1.0, 0.0, "log-odds of the uncalibrated model" if c.method == "isotonic" else "log-odds"


def explain(predictor: Predictor, inputs: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Contribution of each model feature (columns) for each applicant (rows), and the base value."""
    s, base = _raw_shap(predictor, predictor.encode(inputs))
    a, b, _ = scale(predictor)
    parents = [parent_feature(n) for n in predictor.meta["encoded_features"]]
    grouped = pd.DataFrame(a * s).T.groupby(parents).sum().T
    grouped.index = inputs.index
    return grouped[MODEL_FEATURES], a * base + b


def value_text(feature: str, v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "not provided"
    if feature in CATEGORICAL:
        return str(v).replace("_", " ").lower()
    v = float(v)
    return {"annual_inc": f"${v:,.0f}", "loan_amnt": f"${v:,.0f}", "revol_bal": f"${v:,.0f}", "term": f"{v:.0f} months",
            "dti": f"{v:.1f}%", "revol_util": f"{v:.0f}%", "emp_length": "10+ years" if v >= 10 else f"{v:.0f} years",
            "credit_history_months": f"{v / 12:.0f} years", "loan_to_income": f"{v:.0%} of income",
            "principal_to_income": f"{v:.1%} of monthly income", "revol_bal_to_income": f"{v:.0%} of income",
            }.get(feature, f"{v:.0f}")


def drivers(predictor: Predictor, inputs: pd.DataFrame, top: int = 4) -> list[dict]:
    """Main risk-increasing and risk-reducing factors for each applicant, with the applicant's own values."""
    contrib, base = explain(predictor, inputs)
    values = predictor.features(inputs).assign(fico_score=clean_inputs(inputs)["fico_score"])   # show the entered score
    out = []
    for i in range(len(inputs)):
        c = contrib.iloc[i].sort_values()
        item = lambda f: {"feature": f, "label": FEATURE_LABELS[f], "value": value_text(f, values.iloc[i][f]),  # noqa: B023,E731
                          "contribution": float(contrib.iloc[i][f])}  # noqa: B023
        out.append({"increasing": [item(f) for f in c.index[::-1][:top] if c[f] > 0.005],
                    "reducing": [item(f) for f in c.index[:top] if c[f] < -0.005],
                    "base": float(base[i]), "log_odds": float(base[i] + c.sum())})
    return out


def plain_language(d: dict, pd_: float, average: float) -> str:
    phrase = lambda items: ", ".join(f"{x['label'].lower().replace('fico', 'FICO')} ({x['value']})" for x in items[:3])  # noqa: E731
    side = "below" if pd_ < average else "above"
    parts = [f"This applicant's estimated risk is {side} the {average:.1%} average among past borrowers."]
    if d["reducing"]:
        parts.append(f"Lowering it most: {phrase(d['reducing'])}.")
    if d["increasing"]:
        parts.append(f"Raising it most: {phrase(d['increasing'])}.")
    return " ".join(parts)


def driver_summary(predictor: Predictor, inputs: pd.DataFrame, top: int = 2) -> pd.Series:
    """Two strongest factors in each direction for every row, fast enough for a large batch."""
    if len(inputs) == 0:
        return pd.Series([], dtype=object, index=inputs.index)
    c, _ = explain(predictor, inputs)
    V, names = c.to_numpy(), np.array([FEATURE_LABELS[f] for f in c.columns])
    order = np.argsort(V, axis=1)
    text = []
    for v, o in zip(V, order):
        up = [f"+ {names[j]}" for j in o[::-1][:top] if v[j] > 0.005]
        down = [f"- {names[j]}" for j in o[:top] if v[j] < -0.005]
        text.append("; ".join(up + down))
    return pd.Series(text, index=inputs.index, dtype=object)
