"""Evaluate stored predictions once real repayment outcomes are known."""
from __future__ import annotations

import pandas as pd

from src.evaluation import metrics as M

OUTCOME_COLUMNS = ["customer_id", "actual_outcome", "outcome_date", "evaluation_horizon_months"]
OUTCOME_VALUES = {"charged off": 1, "default": 1, "defaulted": 1, "1": 1, "1.0": 1, "fully paid": 0, "paid": 0, "repaid": 0, "0": 0, "0.0": 0}


def parse_outcomes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate an outcomes file. Unresolved statuses are dropped, not guessed."""
    miss = [c for c in OUTCOME_COLUMNS if c not in df]
    if miss:
        raise ValueError(f"Missing columns: {', '.join(miss)}")
    out, notes = df.copy(), []
    out["customer_id"] = out["customer_id"].astype("string").str.strip()
    out["y"] = out["actual_outcome"].astype("string").str.strip().str.lower().map(OUTCOME_VALUES)
    out["outcome_date"] = pd.to_datetime(out["outcome_date"], errors="coerce")
    for mask, text in ((out["y"].isna(), "rows without a final outcome were skipped"),
                       (out["outcome_date"].isna(), "rows without a valid outcome date were skipped"),
                       (out["customer_id"].duplicated(), "duplicate customer IDs were skipped")):
        if mask.any():
            notes.append(f"{int(mask.sum())} {text}")
    return out[out["y"].notna() & out["outcome_date"].notna() & ~out["customer_id"].duplicated()], notes


def evaluate_outcomes(predictions: pd.DataFrame, outcomes: pd.DataFrame, threshold: float, reference: dict, *, expected_version: str | None = None) -> dict:
    """Join on customer ID and compare with test-set performance. Metrics are reported per model version."""
    o, notes = parse_outcomes(outcomes)
    p = predictions[["customer_id", "predicted_pd", "model_version"]].dropna(subset=["predicted_pd"]).copy()
    p["customer_id"] = p["customer_id"].astype("string")
    p["customer_id"] = p["customer_id"].str.strip()
    if p.customer_id.fillna("").eq("").any() or p.customer_id.duplicated().any():
        raise ValueError("Predictions require unique, nonempty customer IDs.")
    p["predicted_pd"] = pd.to_numeric(p.predicted_pd, errors="coerce")
    if not p.predicted_pd.between(0, 1).fillna(False).all():
        raise ValueError("Default probabilities must be between 0 and 1.")
    if p.model_version.astype("string").fillna("").str.strip().eq("").any():
        raise ValueError("Missing prediction model version.")
    m = p.merge(o, on="customer_id", how="inner", suffixes=("", "_actual"), validate="one_to_one")
    if len(o) > len(m):
        notes.append(f"{len(o) - len(m)} outcomes had no stored prediction")
    if m["model_version"].nunique() > 1:
        raise ValueError("Predictions come from more than one model version. Evaluate them separately.")
    if expected_version and not m.model_version.eq(expected_version).all():
        raise ValueError("Prediction version differs from the reference model.")
    if "model_version_actual" in m and not m.model_version.eq(m.model_version_actual).fillna(False).all():
        raise ValueError("Outcome and prediction versions differ.")
    if len(m) < 30 or m["y"].nunique() < 2:
        raise ValueError(f"Need at least 30 matched outcomes with both repaid and defaulted loans. Found {len(m)}.")
    y = m["y"].astype(int).to_numpy()
    e = M.evaluate(y, m["predicted_pd"].to_numpy(), threshold)
    gap = e["observed_default_rate"] - e["mean_predicted_pd"]
    se = (e["mean_predicted_pd"] * (1 - e["mean_predicted_pd"]) / len(m)) ** 0.5
    signals = []
    if abs(gap) > 2 * se and abs(gap) > 0.02:
        signals.append(f"Observed defaults are {abs(gap):.1%} {'above' if gap > 0 else 'below'} the prediction")
    if len(m) >= 500 and e["roc_auc"] < reference["roc_auc"] - 0.03:
        signals.append(f"ROC-AUC fell from {reference['roc_auc']:.3f} to {e['roc_auc']:.3f}")
    if len(m) < 500:
        rec = "Too few outcomes for a retraining decision. Keep collecting."
    elif signals:
        rec = "Review the model. Try recalibration first, then retraining if ranking has also weakened."
    else:
        rec = "No retraining needed on this evidence."
    return {"metrics": e, "matched": len(m), "model_version": m["model_version"].iloc[0], "notes": notes, "signals": signals,
            "recommendation": rec, "calibration": M.calibration_table(y, m["predicted_pd"].to_numpy(), 5 if len(m) < 500 else 10)}
