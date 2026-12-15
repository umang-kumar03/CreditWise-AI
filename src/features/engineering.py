"""Value normalization and feature engineering, shared by training and serving."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CATEGORICAL, HOME_OWNERSHIP, MODEL_FEATURES, MODEL_INPUTS, PURPOSES


def fico_band_midpoint(score):
    """Map any FICO score to the midpoint of its 5-point band.

    Lending Club reported scores as bands such as 675-679, so the training value for that band is
    677. Applying the same map to a single entered score keeps training and serving identical.
    The top band is reported as 845-850.
    """
    s = np.asarray(score, dtype=float)
    return np.minimum(np.floor(s / 5) * 5, 845) + 2


def parse_emp_length(s: pd.Series) -> pd.Series:
    """'10+ years' -> 10, '< 1 year' -> 0, 'n/a' -> missing, 12 -> 10."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float).clip(upper=10)
    t = s.astype("string").str.strip().str.lower()
    num = pd.to_numeric(t.str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce").astype(float)
    num = num.mask(t.str.startswith("<").fillna(False).astype(bool), 0.0)
    return num.clip(upper=10)


def parse_number(s: pd.Series) -> pd.Series:
    """Read '13.99%', '$12,000', ' 36 months' as numbers. Anything else becomes missing."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype("string").str.strip().str.lower().str.replace(r"[,$%]", "", regex=True)
    t = t.str.replace(r"\s*(months?|mths?|mos?|usd)\.?$", "", regex=True).str.strip()
    return pd.to_numeric(t, errors="coerce").astype(float)


def normalize_category(s: pd.Series, name: str) -> pd.Series:
    """Upper/lower-case and spacing fixes. Unknown values are kept so validation can report them."""
    t = s.astype("string").str.strip()
    if name == "home_ownership":
        t = t.str.upper().replace({"ANY": "OTHER", "NONE": "OTHER", "OWNED": "OWN", "RENTED": "RENT",
                                   "RENTAL": "RENT", "OWNER": "OWN"})
    else:
        t = t.str.lower().str.replace(r"[\s\-]+", "_", regex=True).replace({"educational": "other"})
    return t.astype(object).where(t.notna(), None)


ALLOWED = {"home_ownership": set(HOME_OWNERSHIP), "purpose": set(PURPOSES)}


def clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the MODEL_INPUTS columns with consistent types. Missing columns become missing values."""
    out = pd.DataFrame(index=df.index)
    for c in MODEL_INPUTS:
        s = df[c] if c in df else pd.Series(np.nan, index=df.index, dtype=float)
        if c in CATEGORICAL:
            out[c] = normalize_category(s, c)
        elif c == "emp_length":
            out[c] = parse_emp_length(s)
        else:
            out[c] = parse_number(s)
    return out


def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to cleaned inputs. Stateless, so it is safe in training and serving."""
    f = clean[MODEL_INPUTS].copy()
    f["fico_score"] = fico_band_midpoint(f["fico_score"])
    inc = f["annual_inc"].where(f["annual_inc"] > 0)
    f["loan_to_income"] = f["loan_amnt"] / inc
    # Principal due per month over monthly income. Uses no interest rate, so it is known before pricing.
    f["principal_to_income"] = (f["loan_amnt"] / f["term"]) / (inc / 12)
    f["revol_bal_to_income"] = f["revol_bal"] / inc
    for c in CATEGORICAL:
        f[c] = f[c].astype(object)
    return f[MODEL_FEATURES]
