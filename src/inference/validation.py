"""Row-level data quality checks for uploaded or entered applicants."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.engineering import ALLOWED, clean_inputs
from src.features.schema import CATEGORICAL, FIELDS, MODEL_INPUTS, SUPPORTED_TERMS


@dataclass
class ValidationResult:
    valid: pd.DataFrame                # cleaned inputs + customer_id, int_rate and row checks
    invalid: pd.DataFrame              # rows that cannot be processed, with the reason
    summary: dict
    column_warnings: list[str] = field(default_factory=list)


def _blank(s: pd.Series) -> pd.Series:
    return s.isna() | s.astype("string").str.strip().str.lower().isin(["", "nan", "none", "null", "na"]).fillna(True)


def validate(df: pd.DataFrame, domain: dict | None = None) -> ValidationResult:
    """Split rows into processable and invalid.

    Invalid: a value is unreadable, impossible or outside hard limits.
    Processable: everything else. Missing non-critical values use the saved training medians and are listed in
    `imputed`. Missing critical values are never filled in: the row gets no PD and asks for information.
    """
    df = df.reset_index(drop=True)
    n = len(df)
    clean = clean_inputs(df)
    raw = {c: df[c] if c in df else pd.Series(np.nan, index=df.index) for c in MODEL_INPUTS}
    reasons = [[] for _ in range(n)]
    imputed = [[] for _ in range(n)]
    notes = [[] for _ in range(n)]
    needs = [[] for _ in range(n)]
    warn: list[str] = []

    def add(mask, bucket, text):
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            bucket[i].append(text)

    for c in MODEL_INPUTS:
        f, blank = FIELDS[c], _blank(raw[c])
        if c == "emp_length":
            blank |= raw[c].astype("string").str.strip().str.lower().eq("n/a").fillna(False)
        lab = f.label.split(" (")[0]
        if c in CATEGORICAL:
            unseen = ~blank & ~clean[c].isin(ALLOWED[c])
            add(unseen, notes, f"unsupported {lab.lower()}")
            clean.loc[unseen | blank, c] = None
        else:
            add(~blank & clean[c].isna(), reasons, f"{lab}: not a number")
            v = clean[c]
            add(v.notna() & ((v < f.lo) | (v > f.hi)), reasons, f"{lab}: outside {f.lo:g} to {f.hi:g}")
        add(blank, needs if f.critical else imputed, lab)

    cid = df["customer_id"] if "customer_id" in df else pd.Series(pd.NA, index=df.index, dtype="string")
    cid = cid.astype("string").str.strip()
    cid = cid.where(cid.notna() & (cid != ""), pd.Series([f"ROW-{i + 1}" for i in range(n)], index=df.index, dtype="string"))
    dup = cid.duplicated(keep="first")
    add(dup, reasons, "Customer ID: duplicate of an earlier row")

    rate = pd.Series(np.nan, index=df.index)
    if "int_rate" in df:
        from src.features.engineering import parse_number
        rate = parse_number(df["int_rate"])
        bad = (~_blank(df["int_rate"]) & rate.isna()) | (rate < 0) | (rate > 100)
        add(bad, reasons, "Interest rate: not a valid percentage")

    inconsistent = (clean["open_acc"] > clean["total_acc"]).fillna(False)
    add(inconsistent, notes, "open accounts exceed total accounts")
    lti = (clean["loan_amnt"] / clean["annual_inc"]) > 1
    add(lti.fillna(False), notes, "loan exceeds annual income")
    add((clean["annual_inc"] < 5000).fillna(False), notes, "income looks monthly or incomplete")

    outside = [[] for _ in range(n)]
    ood = [[] for _ in range(n)]
    if domain:
        add((clean["term"].notna() & ~clean["term"].isin(SUPPORTED_TERMS)), outside, "loan term is not 36 or 60 months")
        num = domain["numeric"]
        for c in ("fico_score", "loan_amnt", "dti"):
            lo, hi = num[c]["min"], num[c]["max"]
            lo = 660 if c == "fico_score" else lo
            v = clean[c]
            text = f"{FIELDS[c].label.split(' (')[0].lower()} is outside the training range {lo:,.0f} to {hi:,.0f}"
            add((v.notna() & ((v < lo) | (v > (850 if c == "fico_score" else hi)))), outside, text)
        for c in num:
            if c in MODEL_INPUTS and c not in ("fico_score", "loan_amnt", "dti", "term"):
                v = clean[c]
                add((v.notna() & ((v < num[c]["p001"]) | (v > num[c]["p999"]))), ood, FIELDS[c].label.split(" (")[0].lower())

    # Column-level unit checks: these cannot be decided from one row
    if n >= 5:
        for c, limit in (("revol_util", 1.5), ("dti", 1.5)):
            v = clean[c].dropna()
            if len(v) >= 5 and v.max() <= limit and v.max() > 0:
                warn.append(f"{FIELDS[c].label}: every value is at most {v.max():.2f}. If these are fractions, multiply by 100.")
        if clean["annual_inc"].median() < 10000:
            warn.append("Annual income: the median is under $10,000. Check that the column is not monthly.")

    join = lambda b: ["; ".join(x) for x in b]  # noqa: E731
    checks = pd.DataFrame({"customer_id": cid, "int_rate": rate, "imputed": join(imputed), "n_imputed": [len(x) for x in imputed],
                           "missing_critical": join(needs), "notes": join(notes), "outside_domain": join(outside),
                           "unusual_values": join(ood), "n_unusual": [len(x) for x in ood],
                           "inconsistent": inconsistent | lti.fillna(False)})
    bad = np.array([bool(r) for r in reasons], dtype=bool)
    full = pd.concat([checks, clean], axis=1)
    invalid = df[bad].copy()
    invalid.insert(0, "row_number", np.flatnonzero(bad) + 1)
    invalid.insert(1, "problem", [x for x, b in zip(join(reasons), bad) if b])
    return ValidationResult(
        valid=full[~bad].reset_index(drop=True), invalid=invalid.reset_index(drop=True), column_warnings=warn,
        summary={"rows": n, "valid_rows": int((~bad).sum()), "invalid_rows": int(bad.sum()),
                 "duplicate_ids": int(dup.sum()), "rows_with_imputed_values": int((full["n_imputed"][~bad] > 0).sum()),
                 "rows_missing_critical": int((full["missing_critical"][~bad] != "").sum()),
                 "rows_outside_domain": int((full["outside_domain"][~bad] != "").sum()),
                 "missing_by_field": {c: int(_blank(raw[c]).sum()) for c in MODEL_INPUTS if c in df and _blank(raw[c]).any()}})
