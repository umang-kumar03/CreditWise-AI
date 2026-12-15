"""Deterministic stress tests. Scenarios are hypothetical settings, not forecasts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.finance.engine import Assumptions, evaluate_loans


@dataclass(frozen=True)
class Scenario:
    name: str
    pd_multiplier: float = 1.0
    lgd_add_pts: float = 0.0
    funding_add_pts: float = 0.0
    exposure_factor: float = 1.0

    def __post_init__(self):
        if self.pd_multiplier < 0 or self.exposure_factor < 0:
            raise ValueError("Multipliers cannot be negative")


SCENARIOS = [Scenario("Normal conditions"), Scenario("Mild downturn", 1.3, 5, 0.5), Scenario("Severe downturn", 1.8, 12, 1.5)]


def stressed_pd(pd_, multiplier):
    """Multiply and cap at 1, so a stressed PD is always a valid probability."""
    return np.clip(np.asarray(pd_, float) * multiplier, 0, 1)


def run_stress(d: pd.DataFrame, a: Assumptions, scenarios=SCENARIOS) -> pd.DataFrame:
    """Reprice the same loans under each scenario. Contract rates stay fixed, because the loans are already priced."""
    s = d[d["predicted_pd"].notna()]
    clip = lambda v: float(np.clip(v, 0, 100))  # noqa: E731
    rows = []
    for sc in [Scenario("Baseline"), *scenarios]:
        b = a.with_(lgd_36_pct=clip(a.lgd_36_pct + sc.lgd_add_pts), lgd_60_pct=clip(a.lgd_60_pct + sc.lgd_add_pts),
                    funding_cost_pct=clip(a.funding_cost_pct + sc.funding_add_pts))
        P = s["loan_amnt"] * sc.exposure_factor
        p = stressed_pd(s["predicted_pd"], sc.pd_multiplier)
        f = evaluate_loans(p, P, s["term"], b, s["interest_rate_pct"])
        total = P.sum()
        rows.append({"scenario": sc.name, "exposure": float(total), "expected_credit_loss": float(f["expected_credit_loss"].sum()),
                     "expected_profit": float(f["expected_profit"].sum()),
                     "exposure_weighted_pd": float((p * P).sum() / total) if total else 0.0,
                     "loss_rate_pct": float(100 * f["expected_credit_loss"].sum() / total) if total else 0.0})
    out = pd.DataFrame(rows)
    for c in ("expected_credit_loss", "expected_profit", "exposure_weighted_pd"):
        out[c + "_change"] = out[c] - out[c].iloc[0]
    return out.iloc[1:].reset_index(drop=True)
