"""Synthetic demonstration applicants.

A Gaussian copula: draw correlated normals, turn them into ranks, then read each column's training quantiles.
Only aggregate statistics are stored, so no generated row is a copy of a real borrower. Used for demos and tests,
never for training.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from src.features.schema import CATEGORICAL, MODEL_INPUTS
from src.utils.config import ARTIFACTS

STATS = ARTIFACTS / "metadata" / "synthetic_generator.json"
NUM = [c for c in MODEL_INPUTS if c not in CATEGORICAL] + ["int_rate"]
COLUMNS = ["customer_id", *MODEL_INPUTS, "int_rate"]


def fit_statistics(d: pd.DataFrame) -> dict:
    z = np.column_stack([norm.ppf((rankdata(d[c].fillna(d[c].median())) - .5) / len(d)) for c in NUM])
    q = np.linspace(0.002, 0.998, 250)
    return {"columns": NUM, "correlation": np.corrcoef(z.T).round(4).tolist(),
            "quantiles": {c: np.quantile(d[c].dropna(), q, method="nearest").astype(float).round(3).tolist() for c in NUM},
            "categories": {c: d[c].value_counts(normalize=True).round(5).to_dict() for c in CATEGORICAL}}


def generate(n: int, seed: int, stats: dict | None = None) -> pd.DataFrame:
    s = stats or json.loads(STATS.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    u = norm.cdf(rng.multivariate_normal(np.zeros(len(NUM)), np.array(s["correlation"]), size=n, method="eigh"))
    d = pd.DataFrame({c: np.array(s["quantiles"][c])[np.minimum((u[:, i] * 250).astype(int), 249)] for i, c in enumerate(NUM)})
    for c in CATEGORICAL:
        k, p = zip(*s["categories"][c].items())
        d[c] = rng.choice(np.array(k, dtype=object), n, p=np.array(p) / sum(p))
    d["annual_inc"] = (d["annual_inc"] * rng.uniform(.97, 1.03, n)).round(-2)
    d["revol_bal"] = (d["revol_bal"] * rng.uniform(.95, 1.05, n)).round(0)
    d["loan_amnt"] = (d["loan_amnt"] / 100).round() * 100
    d["fico_score"] = d["fico_score"] + rng.integers(-2, 3, n)
    d["total_acc"] = np.maximum(d["total_acc"], d["open_acc"])
    ints = ["loan_amnt", "term", "fico_score", "delinq_2yrs", "credit_history_months", "open_acc", "total_acc",
            "inq_last_6mths", "mort_acc", "pub_rec", "annual_inc", "revol_bal"]
    d[ints] = d[ints].round().astype(int)
    d["emp_length"] = d["emp_length"].round().astype("Int64")
    d.loc[rng.random(n) < 0.03, "emp_length"] = pd.NA
    d["customer_id"] = [f"SYN-{i + 1:05d}" for i in range(n)]
    return d[COLUMNS]
