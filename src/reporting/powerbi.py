"""Star-schema tables for Power BI."""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd

from src.portfolio.intelligence import GROUPS, kpis, segments, with_group
from src.utils.config import ARTIFACTS

TABLES = ["fact_customer_assessment", "dim_risk_category", "dim_policy_status", "portfolio_summary", "segment_analysis",
          "model_performance", "policy_comparison", "optimization_results", "stress_testing_results"]
_KEEP = ["customer_id", "loan_amnt", "term", "annual_inc", "fico_score", "dti", "purpose", "home_ownership", "emp_length",
         "interest_rate_pct", "predicted_pd", "repayment_probability", "risk_category", "expected_interest_income",
         "funding_cost", "operating_cost", "expected_credit_loss", "expected_profit", "policy_status", "policy_reason",
         "model_version"]


def model_performance() -> pd.DataFrame:
    m = json.loads((ARTIFACTS / "metrics" / "model_comparison.json").read_text(encoding="utf-8"))
    keys = ["loans", "roc_auc", "pr_auc", "ks", "gini", "brier", "log_loss", "ece", "accuracy", "precision", "recall", "f1",
            "specificity", "observed_default_rate", "mean_predicted_pd"]
    return pd.DataFrame([{"model_name": n, "dataset": s, **{k: v[s][k] for k in keys}}
                         for n, v in m.items() for s in ("valid", "test", "oot36")])


def build_tables(batch: pd.DataFrame, policies: pd.DataFrame | None = None, strategies: pd.DataFrame | None = None,
                 stress: pd.DataFrame | None = None, selected=None) -> dict[str, pd.DataFrame]:
    """Tables from actual results. Analyses that have not been run are left out rather than filled in."""
    fact = batch[_KEEP].copy()
    fact["income_group"] = with_group(batch, "Income group").astype(str)
    fact["credit_score_group"] = with_group(batch, "Credit score group").astype(str)
    fact["portfolio_selected"] = "Not run" if selected is None else pd.Series(selected, index=batch.index).map({True: "Selected", False: "Not selected"})
    k = kpis(batch)
    t = {"fact_customer_assessment": fact,
         "dim_risk_category": pd.DataFrame({"risk_category": ["Low", "Medium", "High", "Not scored"], "sort_order": [1, 2, 3, 4],
                                            "color": ["#16803C", "#D97706", "#DC2626", "#64748B"]}),
         "dim_policy_status": pd.DataFrame({"policy_status": ["Eligible under policy", "Manual review required", "Not eligible under policy",
                                                              "Additional information required", "Outside supported model domain"],
                                            "sort_order": range(1, 6)}),
         "portfolio_summary": pd.DataFrame({"metric": list(k), "value": list(k.values())}),
         "segment_analysis": pd.concat([segments(batch, g).assign(segment_type=g) for g in GROUPS], ignore_index=True),
         "model_performance": model_performance()}
    for name, frame in (("policy_comparison", policies), ("optimization_results", strategies), ("stress_testing_results", stress)):
        if frame is not None:
            t[name] = frame
    return t


def to_zip(tables: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in tables.items():
            z.writestr(f"{n}.csv", d.to_csv(index=False))
    return buf.getvalue()
