"""Lending policy rules and the decision status for each applicant."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

ELIGIBLE = "Eligible under policy"
REVIEW = "Manual review required"
NOT_ELIGIBLE = "Not eligible under policy"
NEEDS_INFO = "Additional information required"
OUTSIDE = "Outside supported model domain"
STATUSES = [ELIGIBLE, REVIEW, NOT_ELIGIBLE, NEEDS_INFO, OUTSIDE]


@dataclass(frozen=True)
class Policy:
    name: str = "Balanced"
    max_pd: float = 0.18
    min_fico: int = 660
    max_dti: float = 35.0
    max_loan: float = 35000.0
    min_profit: float = 0.0             # USD per loan
    review_margin: float = 0.02         # PD within this distance of the cut-off goes to a person
    max_portfolio_pd: float = 0.15      # exposure-weighted PD limit for the approved book
    max_imputed: int = 2                # more filled-in values than this goes to a person
    max_unusual: int = 2

    def __post_init__(self):
        if not 0 < self.max_pd < 1:
            raise ValueError("Maximum default probability must be between 0 and 1")
        if not 0 <= self.review_margin < 1 or not 0 < self.max_portfolio_pd <= 1:
            raise ValueError("Review margin and portfolio limit must be probabilities")

    def with_(self, **kw) -> "Policy":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


def preset_policies(thresholds: dict) -> dict[str, Policy]:
    """Cut-offs come from the validation window (see models/train.py). Other limits are stated choices."""
    t = thresholds["policy_max_pd"]
    return {"Conservative": Policy("Conservative", t["conservative"], 700, 25, 25000, 100, 0.015, 0.09),
            "Balanced": Policy("Balanced", t["balanced"], 670, 30, 35000, 0, 0.02, 0.13),
            "Aggressive": Policy("Aggressive", t["aggressive"], 660, 35, 35000, 0, 0.025, 0.18)}


def risk_category(pd_, bands: dict) -> np.ndarray:
    p = np.asarray(pd_, float)
    out = np.select([np.isnan(p), p < bands["low_max"], p < bands["medium_max"]], ["Not scored", "Low", "Medium"], "High")
    return out.astype(object)


def apply_policy(d: pd.DataFrame, policy: Policy) -> pd.DataFrame:
    """Decide a status and reason per row. Needs predicted_pd, expected_profit, inputs and validation checks.

    Order matters: an unsupported or incomplete application is never declined or approved on its PD.
    """
    n = len(d)
    get = lambda c, default: d[c] if c in d else pd.Series([default] * n, index=d.index)  # noqa: E731
    p, profit = d["predicted_pd"].to_numpy(float), d["expected_profit"].to_numpy(float)
    status, reason = np.full(n, ELIGIBLE, object), np.full(n, "", object)
    hard = [(d["fico_score"].to_numpy(float) < policy.min_fico, f"credit score below {policy.min_fico}"),
            (d["dti"].to_numpy(float) > policy.max_dti, f"debt-to-income above {policy.max_dti:g}%"),
            (d["loan_amnt"].to_numpy(float) > policy.max_loan, f"loan above ${policy.max_loan:,.0f}"),
            (p > policy.max_pd + policy.review_margin, f"default probability above {policy.max_pd:.1%}"),
            (profit < policy.min_profit, f"expected profit below ${policy.min_profit:,.0f}")]
    soft = [(np.abs(p - policy.max_pd) <= policy.review_margin, "default probability is close to the cut-off"),
            (get("n_imputed", 0).to_numpy(int) > policy.max_imputed, "several values were missing"),
            (get("n_unusual", 0).to_numpy(int) >= policy.max_unusual, "several values are unusual for the training data"),
            (get("inconsistent", False).to_numpy(bool), "financial details look inconsistent"),
            (get("notes", "").astype(str).str.contains("unsupported").to_numpy(), "a category is not supported")]

    def collect(rules):
        txt = [[] for _ in range(n)]
        for mask, t in rules:
            for i in np.flatnonzero(mask):
                txt[i].append(t)
        return txt

    h, s = collect(hard), collect(soft)
    miss, out = get("missing_critical", "").fillna("").astype(str), get("outside_domain", "").fillna("").astype(str)
    for i in range(n):
        if miss.iloc[i]:
            status[i], reason[i] = NEEDS_INFO, f"missing: {miss.iloc[i].lower()}"
        elif out.iloc[i]:
            status[i], reason[i] = OUTSIDE, out.iloc[i]
        elif h[i]:
            status[i], reason[i] = NOT_ELIGIBLE, "; ".join(h[i])
        elif s[i]:
            status[i], reason[i] = REVIEW, "; ".join(s[i])
    return pd.DataFrame({"policy_status": status, "policy_reason": reason}, index=d.index)


def policy_summary(d: pd.DataFrame, policy: Policy) -> dict:
    """Portfolio result if every eligible applicant were funded. Manual review cases are not counted as funded."""
    st = apply_policy(d, policy)["policy_status"]
    e = d[(st == ELIGIBLE).to_numpy()]
    L = e["loan_amnt"].sum()
    ew = float((e["predicted_pd"] * e["loan_amnt"]).sum() / L) if L else 0.0
    return {"policy": policy.name, "eligible": int(len(e)), "manual_review": int((st == REVIEW).sum()),
            "not_eligible": int((st == NOT_ELIGIBLE).sum()),
            "other": int(st.isin([NEEDS_INFO, OUTSIDE]).sum()),
            "exposure": float(L), "expected_credit_loss": float(e["expected_credit_loss"].sum()),
            "expected_profit": float(e["expected_profit"].sum()),
            "average_pd": float(e["predicted_pd"].mean()) if len(e) else 0.0, "exposure_weighted_pd": ew,
            "portfolio_limit": policy.max_portfolio_pd, "within_portfolio_limit": bool(ew <= policy.max_portfolio_pd)}


def compare_policies(d: pd.DataFrame, policies) -> pd.DataFrame:
    return pd.DataFrame([policy_summary(d, p) for p in policies])
