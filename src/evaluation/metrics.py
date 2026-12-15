"""Evaluation metrics computed from labels and predicted probabilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as skm


def ks_statistic(y, p) -> float:
    """Largest gap between the score distributions of defaulters and repayers."""
    fpr, tpr, _ = skm.roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ks_threshold(y, p) -> float:
    fpr, tpr, t = skm.roc_curve(y, p)
    return float(t[np.argmax(tpr - fpr)])


def recall_at_top(y, p, share: float = 0.2) -> float:
    """Share of all defaulters found in the riskiest `share` of applicants."""
    y, p = np.asarray(y), np.asarray(p)
    k = int(np.ceil(share * len(p)))
    return float(y[np.argsort(-p, kind="stable")[:k]].sum() / max(y.sum(), 1))


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of predicted PD against the observed default rate."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), min(bins, len(d)), labels=False)
    return d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), loans=("y", "size")).reset_index()


def expected_calibration_error(y, p, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((t["loans"] * (t["predicted"] - t["observed"]).abs()).sum() / t["loans"].sum())


def threshold_metrics(y, p, threshold: float) -> dict:
    y, hat = np.asarray(y).astype(int), (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, hat, labels=[0, 1]).ravel()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"threshold": float(threshold), "accuracy": float((tp + tn) / len(y)), "precision": float(prec),
            "recall": float(rec), "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
            "specificity": float(tn / max(tn + fp, 1)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate(y, p, threshold: float) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    auc = float(skm.roc_auc_score(y, p))
    return {"loans": int(len(y)), "observed_default_rate": float(y.mean()), "mean_predicted_pd": float(p.mean()),
            "roc_auc": auc, "gini": 2 * auc - 1, "pr_auc": float(skm.average_precision_score(y, p)),
            "ks": ks_statistic(y, p), "brier": float(skm.brier_score_loss(y, p)),
            "log_loss": float(skm.log_loss(y, p)), "ece": expected_calibration_error(y, p),
            "recall_top20": recall_at_top(y, p), **threshold_metrics(y, p, threshold)}


def curve_points(y, p, n: int = 200) -> dict:
    """Down-sampled ROC and precision-recall curves, small enough to ship with the app."""
    fpr, tpr, _ = skm.roc_curve(y, p)
    prec, rec, _ = skm.precision_recall_curve(y, p)
    pick = lambda a: np.unique(np.linspace(0, len(a) - 1, n).astype(int))  # noqa: E731
    i, j = pick(fpr), pick(rec)
    return {"fpr": fpr[i].round(5).tolist(), "tpr": tpr[i].round(5).tolist(),
            "recall": rec[j].round(5).tolist(), "precision": prec[j].round(5).tolist()}


def threshold_table(y, p) -> pd.DataFrame:
    return pd.DataFrame([threshold_metrics(y, p, t) for t in np.round(np.arange(0.05, 0.51, 0.025), 3)])
