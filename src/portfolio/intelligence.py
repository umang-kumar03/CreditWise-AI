"""Portfolio KPIs, segments and concentration for a batch of proposed applications."""
from __future__ import annotations

import pandas as pd

from src.policies.engine import ELIGIBLE, NEEDS_INFO, NOT_ELIGIBLE, OUTSIDE, REVIEW

GROUPS = {
    "Loan purpose": ("purpose", None, None),
    "Income group": ("annual_inc", [0, 40e3, 60e3, 80e3, 120e3, float("inf")],
                     ["Under $40k", "$40k-60k", "$60k-80k", "$80k-120k", "$120k and over"]),
    "Credit score group": ("fico_score", [0, 680, 700, 720, 740, 780, 851],
                           ["Under 680", "680-699", "700-719", "720-739", "740-779", "780 and over"]),
    "Loan amount group": ("loan_amnt", [0, 5e3, 10e3, 15e3, 25e3, float("inf")],
                          ["Under $5k", "$5k-10k", "$10k-15k", "$15k-25k", "$25k and over"]),
    "Loan duration": ("term", None, None),
    "Employment category": ("emp_length", [0, 1, 3, 6, 10, 100],
                            ["Under 1 year", "1-2 years", "3-5 years", "6-9 years", "10+ years"]),
    "Risk category": ("risk_category", None, None),
}


def kpis(d: pd.DataFrame) -> dict:
    s = d[d["predicted_pd"].notna()]
    L = s["loan_amnt"].sum()
    st = d["policy_status"]
    return {"customers": int(len(d)), "scored": int(len(s)), "total_requested": float(d["loan_amnt"].sum()),
            "average_pd": float(s["predicted_pd"].mean()) if len(s) else float("nan"),
            "exposure_weighted_pd": float((s["predicted_pd"] * s["loan_amnt"]).sum() / L) if L else float("nan"),
            "expected_credit_loss": float(s["expected_credit_loss"].sum()),
            "expected_profit": float(s["expected_profit"].sum()),
            "eligible": int((st == ELIGIBLE).sum()), "manual_review": int((st == REVIEW).sum()),
            "not_eligible": int((st == NOT_ELIGIBLE).sum()), "needs_information": int((st == NEEDS_INFO).sum()),
            "outside_domain": int((st == OUTSIDE).sum())}


def with_group(d: pd.DataFrame, group: str) -> pd.Series:
    col, edges, labels = GROUPS[group]
    if edges:
        return pd.cut(d[col], edges, labels=labels, right=False).cat.add_categories("Not provided").fillna("Not provided")
    if col == "term":
        return d[col].map(lambda v: "Not provided" if pd.isna(v) else f"{v:.0f} months")
    if col == "risk_category":
        return pd.Categorical(d[col], ["Low", "Medium", "High", "Not scored"], ordered=True)
    return d[col].astype(object).where(d[col].notna(), "not provided").map(lambda v: str(v).replace("_", " ").capitalize())


def segments(d: pd.DataFrame, group: str) -> pd.DataFrame:
    x = d.assign(segment=with_group(d, group), _w=d["predicted_pd"] * d["loan_amnt"], _L=d["loan_amnt"].where(d["predicted_pd"].notna()))
    g = x.groupby("segment", observed=True)
    out = g.agg(customers=("loan_amnt", "size"), exposure=("loan_amnt", "sum"), average_pd=("predicted_pd", "mean"),
                expected_credit_loss=("expected_credit_loss", "sum"), expected_profit=("expected_profit", "sum"),
                _w=("_w", "sum"), _L=("_L", "sum")).reset_index()
    out["exposure_weighted_pd"] = out["_w"] / out["_L"].where(out["_L"] > 0)
    out["share_of_exposure"] = out["exposure"] / max(out["exposure"].sum(), 1)
    out["segment"] = out["segment"].astype(str)
    return out.drop(columns=["_w", "_L"])


def concentration(d: pd.DataFrame) -> dict:
    """Herfindahl-Hirschman index of exposure by purpose: 1/k for k equal segments, 1 for a single one."""
    s = segments(d, "Loan purpose")
    top = s.sort_values("share_of_exposure", ascending=False).iloc[0]
    return {"hhi": float((s["share_of_exposure"] ** 2).sum()), "largest_segment": top["segment"],
            "largest_share": float(top["share_of_exposure"])}
