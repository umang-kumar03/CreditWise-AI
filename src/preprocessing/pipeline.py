"""Preprocessing fitted on training data only, then saved and reused everywhere."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.features.schema import CATEGORICAL, FEATURE_LABELS, MODEL_FEATURES, MODEL_INPUTS, NUMERIC_FEATURES

LOG_FEATURES = {"annual_inc", "loan_amnt", "revol_bal", "loan_to_income", "principal_to_income",
                "revol_bal_to_income"}


class CreditPreprocessor(BaseEstimator, TransformerMixin):
    """Impute, cap and one-hot encode. `linear=True` adds log transforms and scaling for Logistic Regression.

    Learned from training rows only: medians, modes, 0.1/99.9 percentile caps, category levels, means
    and standard deviations.
    Raw inputs are imputed before ratios are recomputed, so a ratio is never imputed separately from its parts.
    """

    def __init__(self, linear: bool = False):
        self.linear = linear

    def fit(self, X: pd.DataFrame, y=None):
        self.medians_ = X[NUMERIC_FEATURES].median().to_dict()
        self.modes_ = {c: X[c].mode().iloc[0] for c in CATEGORICAL}
        q = X[NUMERIC_FEATURES].quantile([0.001, 0.999])
        self.lo_, self.hi_ = q.iloc[0].to_dict(), q.iloc[1].to_dict()
        self.levels_ = {c: sorted(X[c].dropna().unique()) for c in CATEGORICAL}
        self.missing_flags_ = [c for c in NUMERIC_FEATURES if X[c].isna().mean() > 0.005 and c in MODEL_INPUTS]
        self.feature_names_ = (list(NUMERIC_FEATURES) + [f"{c}__missing" for c in self.missing_flags_]
                               + [f"{c}={v}" for c in CATEGORICAL for v in self.levels_[c]])
        if self.linear:
            Z = self._numeric(X)
            self.mean_, self.std_ = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        return self

    def impute(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X.copy()
        for c in NUMERIC_FEATURES:
            if c in MODEL_INPUTS:
                Z[c] = Z[c].fillna(self.medians_[c])
        for c in CATEGORICAL:
            Z[c] = Z[c].where(Z[c].notna(), self.modes_[c])
        inc = Z["annual_inc"]
        Z["loan_to_income"] = Z["loan_amnt"] / inc
        Z["principal_to_income"] = (Z["loan_amnt"] / Z["term"]) / (inc / 12)
        Z["revol_bal_to_income"] = Z["revol_bal"] / inc
        return Z

    def _numeric(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.impute(X)
        cols = []
        for c in NUMERIC_FEATURES:
            v = np.clip(Z[c].to_numpy(float), self.lo_[c], self.hi_[c])
            cols.append(np.log1p(v) if self.linear and c in LOG_FEATURES else v)
        return np.column_stack(cols)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._numeric(X)
        if self.linear:
            Z = (Z - self.mean_) / self.std_
        flags = [X[c].isna().to_numpy(float) for c in self.missing_flags_]
        cats = []
        for c in CATEGORICAL:
            v = X[c].where(X[c].notna(), self.modes_[c]).to_numpy(object)
            cats += [(v == level).astype(float) for level in self.levels_[c]]  # an unseen level is all zeros
        return np.column_stack([Z, *flags, *cats]).astype(np.float32)

    def get_feature_names_out(self, _=None):
        return np.array(self.feature_names_, dtype=object)


def parent_feature(encoded: str) -> str:
    """'purpose=car' -> 'purpose', 'emp_length__missing' -> 'emp_length'."""
    return encoded.split("=")[0].replace("__missing", "")


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


assert set(CATEGORICAL) <= set(MODEL_FEATURES)
