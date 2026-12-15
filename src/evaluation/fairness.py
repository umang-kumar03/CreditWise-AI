"""Subgroup performance on the test set. The data has no protected characteristics, so this is a limited check."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.portfolio.intelligence import with_group


def subgroup_report(d: pd.DataFrame, max_pd: float) -> pd.DataFrame:
    """Calibration, ranking and approval by group. Approval counts only the PD cut-off."""
    d = d.assign(home=d["home_ownership"].str.replace("ANY|NONE", "OTHER", regex=True).str.capitalize())
    groups = {"Income group": with_group(d, "Income group"), "Employment category": with_group(d, "Employment category"),
              "Home ownership": d["home"], "Loan duration": with_group(d, "Loan duration")}
    rows = []
    for g, s in groups.items():
        for k in pd.unique(s.dropna()):
            m = (s == k).to_numpy()
            y, p = d["target"].to_numpy()[m], d["predicted_pd"].to_numpy()[m]
            if len(y) < 200 or len(np.unique(y)) < 2:
                continue
            good = y == 0
            rows.append({"group": g, "segment": str(k), "loans": int(m.sum()), "observed_default_rate": y.mean(),
                         "mean_predicted_pd": p.mean(), "calibration_gap_pts": 100 * (p.mean() - y.mean()),
                         "roc_auc": roc_auc_score(y, p), "approval_rate": (p <= max_pd).mean(),
                         "good_borrowers_declined": (p[good] > max_pd).mean()})
    out = pd.DataFrame(rows)
    best = out.groupby("group")["approval_rate"].transform("max")
    out["approval_ratio_to_highest"] = out["approval_rate"] / best
    return out.sort_values(["group", "segment"]).reset_index(drop=True)
