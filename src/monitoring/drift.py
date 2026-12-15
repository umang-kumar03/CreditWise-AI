"""Compare a new batch with the saved training reference."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features.engineering import fico_band_midpoint
from src.features.schema import CATEGORICAL, FIELDS, MODEL_INPUTS
from src.utils.config import ARTIFACTS

REFERENCE = ARTIFACTS / "metadata" / "drift_reference.json"
MIN_ROWS = 100


def build_reference(inputs: pd.DataFrame, pd_: np.ndarray) -> dict:
    """Decile shares, category shares and missing rates of the training data."""
    ref = {"rows": len(inputs), "numeric": {}, "categorical": {}}
    for c in [*[m for m in MODEL_INPUTS if m not in CATEGORICAL], "predicted_pd"]:
        x = pd.Series(pd_) if c == "predicted_pd" else inputs[c]
        v = x.dropna().to_numpy(float)
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11))[1:-1])
        ref["numeric"][c] = {"edges": edges.tolist(), "share": _shares(v, edges).tolist(), "mean": float(v.mean()),
                             "std": float(v.std()), "p001": float(np.quantile(v, .001)), "p999": float(np.quantile(v, .999)),
                             "missing": float(x.isna().mean())}
    for c in CATEGORICAL:
        ref["categorical"][c] = {"share": inputs[c].value_counts(normalize=True).to_dict(), "missing": float(inputs[c].isna().mean())}
    return ref


def _shares(v, edges) -> np.ndarray:
    return np.bincount(np.searchsorted(edges, v, side="left"), minlength=len(edges) + 1) / max(len(v), 1)


def psi(expected, actual, eps: float = 1e-4) -> float:
    """Population Stability Index: sum((actual - expected) * ln(actual / expected))."""
    e, a = np.clip(np.asarray(expected, float), eps, None), np.clip(np.asarray(actual, float), eps, None)
    return float(((a - e) * np.log(a / e)).sum())


def severity(value: float) -> str:
    return "Stable" if value < 0.10 else "Moderate" if value < 0.25 else "Severe"


def load_reference() -> dict:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def detect(d: pd.DataFrame, ref: dict | None = None) -> dict:
    """Feature-level drift for a scored batch. Says the inputs changed, not that the model got worse."""
    ref = ref or load_reference()
    d = d.assign(fico_score=fico_band_midpoint(d["fico_score"]))   # training scores are band midpoints
    rows = []
    for c, r in ref["numeric"].items():
        v = d[c].dropna().to_numpy(float)
        if not len(v):
            rows.append({"feature": c, "psi": np.nan, "reference": r["mean"], "current": np.nan, "missing_change_pts": 100 * (1 - r["missing"]),
                         "outside_range_pct": np.nan, "severity": "Not available"})
            continue
        s = psi(r["share"], _shares(v, np.array(r["edges"])))
        rows.append({"feature": c, "psi": s, "reference": r["mean"], "current": float(v.mean()),
                     "missing_change_pts": 100 * (float(d[c].isna().mean()) - r["missing"]),
                     "outside_range_pct": 100 * float(((v < r["p001"]) | (v > r["p999"])).mean()), "severity": severity(s)})
    unseen = {}
    for c, r in ref["categorical"].items():
        cur = d[c].value_counts(normalize=True)
        keys = sorted(set(r["share"]) | set(cur.index))
        s = psi([r["share"].get(k, 0) for k in keys], [cur.get(k, 0) for k in keys]) if len(cur) else np.nan
        new = sorted(set(cur.index) - set(r["share"]))
        if new:
            unseen[c] = new
        rows.append({"feature": c, "psi": s, "reference": np.nan, "current": np.nan,
                     "missing_change_pts": 100 * (float(d[c].isna().mean()) - r["missing"]), "outside_range_pct": np.nan,
                     "severity": severity(s) if s == s else "Not available"})
    t = pd.DataFrame(rows)
    t.insert(1, "label", [("Predicted default probability" if f == "predicted_pd" else FIELDS[f].label.split(" (")[0]) for f in t["feature"]])
    t = t.sort_values("psi", ascending=False, na_position="last").reset_index(drop=True)
    severe, moderate = int((t["severity"] == "Severe").sum()), int((t["severity"] == "Moderate").sum())
    alerts = [f"{r.label}: missing rate is {r.missing_change_pts:+.1f} points against training"
              for r in t.itertuples() if abs(r.missing_change_pts) > 5]
    alerts += [f"{FIELDS[c].label}: categories not seen in training: {', '.join(v)}" for c, v in unseen.items()]
    if len(d) < MIN_ROWS:
        rec = f"Only {len(d)} rows. PSI is unreliable under {MIN_ROWS} rows, so treat these scores as indicative."
    elif severe:
        rec = "Review the model before relying on these scores. The applicants differ from the training data."
    elif moderate:
        rec = "Keep monitoring. Some inputs have shifted, so check calibration once outcomes arrive."
    else:
        rec = "No material input drift."
    return {"table": t, "severe": severe, "moderate": moderate, "alerts": alerts, "recommendation": rec,
            "rows": len(d), "reliable": len(d) >= MIN_ROWS}
