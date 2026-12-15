"""One assessment path for the form, the CSV upload, What-If analysis and the API."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.schema import MODEL_INPUTS
from src.finance.engine import Assumptions, evaluate_loans
from src.inference.predictor import Predictor
from src.inference.validation import ValidationResult, validate
from src.policies.engine import Policy, apply_policy, risk_category

FINANCE_COLUMNS = ["interest_rate_pct", "installment", "lgd", "ead", "expected_interest_income", "funding_cost",
                   "operating_cost", "expected_credit_loss", "expected_profit", "expected_return_pct", "breakeven_pd"]


def score(predictor: Predictor, checked: pd.DataFrame) -> pd.DataFrame:
    """Add PD. Rows missing a critical value are not scored, because their PD would be invented."""
    out = checked.copy()
    ok = (out["missing_critical"] == "").to_numpy()
    pd_ = np.full(len(out), np.nan)
    if ok.any():
        pd_[ok] = predictor.predict_pd(out.loc[ok, MODEL_INPUTS])
    out["predicted_pd"], out["repayment_probability"] = pd_, 1 - pd_
    out["risk_category"] = risk_category(pd_, predictor.meta["thresholds"]["risk_bands"])
    out["model_version"] = predictor.version
    return out


def add_finance(scored: pd.DataFrame, a: Assumptions) -> pd.DataFrame:
    """(Re)compute dollars from the stored PD. Never touches the PD."""
    base = scored.drop(columns=[c for c in FINANCE_COLUMNS if c in scored])
    f = evaluate_loans(base["predicted_pd"], base["loan_amnt"], base["term"], a, base["int_rate"])
    f.index = base.index
    return pd.concat([base, f], axis=1)


def add_policy(assessed: pd.DataFrame, policy: Policy) -> pd.DataFrame:
    base = assessed.drop(columns=[c for c in ("policy_status", "policy_reason") if c in assessed])
    return pd.concat([base, apply_policy(base, policy)], axis=1)


def assess(predictor: Predictor, df: pd.DataFrame, a: Assumptions, policy: Policy) -> tuple[pd.DataFrame, ValidationResult]:
    """Validate, score, value and apply policy. Returns processable rows and the validation result."""
    v = validate(df, predictor.meta["domain"])
    return add_policy(add_finance(score(predictor, v.valid), a), policy), v


def what_if(predictor: Predictor, original: dict, changes: dict, a: Assumptions, policy: Policy,
            new_rate: float | None = None) -> pd.DataFrame:
    """Original and modified application, side by side, through the same saved model."""
    unknown = set(changes) - set(MODEL_INPUTS)
    if unknown:
        raise ValueError(f"Unknown inputs: {sorted(unknown)}")
    base_rate = original.get("int_rate")
    base_rate = a.interest_rate_pct if base_rate is None or not np.isfinite(float(base_rate)) else float(base_rate)
    rows = [{**original, "customer_id": "Original", "int_rate": base_rate},
            {**original, **changes, "customer_id": "Scenario", "int_rate": base_rate if new_rate is None else new_rate}]
    out, v = assess(predictor, pd.DataFrame(rows), a, policy)
    if len(v.invalid):
        raise ValueError(v.invalid["problem"].iloc[0])
    return out.set_index("customer_id")
