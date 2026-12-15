"""Training, tuning, imbalance study, calibration and model selection.

Order of decisions, each on data the previous step did not use:
  tune on time-ordered folds inside train -> compare on valid -> calibrate on calib -> lock the choice -> open test.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit

from src.calibration.calibrators import CALIBRATORS
from src.data.cohort import load_cohort, time_aware_sample
from src.evaluation import metrics as M
from src.features.engineering import build_features, clean_inputs
from src.features.schema import MODEL_FEATURES, MODEL_INPUTS, assert_no_leakage
from src.finance.engine import default_assumptions, outcome_profit
from src.models.zoo import EXPLAINABILITY, MODEL_NAMES, SEARCH_SPACE, make_model
from src.preprocessing.pipeline import CreditPreprocessor
from src.utils.config import ARTIFACTS, load_config, sha256
from src.utils.experiments import log_experiment

PREP_VERSION = "1.0.0"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def pd_raw(model, Z) -> np.ndarray:
    return model.predict_proba(Z)[:, 1].astype(float)


def tune(key: str, sample: pd.DataFrame, cfg: dict) -> tuple[dict, list[dict]]:
    """Random search on expanding time-ordered folds. Preprocessing is refitted inside every fold."""
    t = cfg["tuning"]
    X, y = build_features(clean_inputs(sample[MODEL_INPUTS])), sample["target"].to_numpy()
    folds = []
    for tr, va in TimeSeriesSplit(t["cv_splits"]).split(X):
        prep = CreditPreprocessor(linear=key == "logistic_regression").fit(X.iloc[tr])
        folds.append((prep.transform(X.iloc[tr]), y[tr], prep.transform(X.iloc[va]), y[va], prep.feature_names_))
    space = SEARCH_SPACE[key]
    size = int(np.prod([len(v) for v in space.values()]))
    trials = []
    for params in ParameterSampler(space, min(t["n_iter"][key], size), random_state=cfg["seed"]):
        s = [roc_auc_score(yv, pd_raw(make_model(key, names, cfg["seed"], cfg["resources"]["n_jobs"], **params)
                                      .fit(Zt, yt), Zv)) for Zt, yt, Zv, yv, names in folds]
        trials.append({"params": params, "cv_roc_auc": float(np.mean(s)), "cv_std": float(np.std(s))})
    best = max(trials, key=lambda r: r["cv_roc_auc"])
    return best["params"], sorted(trials, key=lambda r: -r["cv_roc_auc"])


def weight_params(key: str, y) -> dict:
    ratio = float((y == 0).sum() / (y == 1).sum())
    if key in ("xgboost", "lightgbm", "catboost"):
        return {"scale_pos_weight": ratio}
    return {"class_weight": "balanced"}


def profit_at_capacity(y, p, d: pd.DataFrame, a, share: float = 0.6) -> float:
    """Simulated profit per $100 lent when the `share` of applicants with the lowest PD is funded."""
    k = np.argsort(p, kind="stable")[: int(share * len(p))]
    g = d.iloc[k]
    return float(100 * outcome_profit(np.asarray(y)[k], g["loan_amnt"], g["term"], a, g["int_rate"]).sum()
                 / g["loan_amnt"].sum())


def score_models(v: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Weighted score. Each criterion is scaled 0-1 between worst and best, with a floor on the range so
    differences too small to matter are not blown up."""
    floor = {"roc_auc": 0.02, "pr_auc": 0.02, "recall_top20": 0.02, "calibrated_brier": 0.002,
             "expected_profit": 0.5, "stability": 0.02, "latency": 2.0, "explainability": 0.5}
    out = pd.DataFrame(index=v.index)
    for c, w in weights.items():
        s = v[c] if c in ("roc_auc", "pr_auc", "recall_top20", "expected_profit", "explainability") else -v[c]
        out[c] = w * (1 - (s.max() - s) / max(s.max() - s.min(), floor[c])).clip(0, 1)
    out["total"] = out.sum(axis=1)
    return out


def run() -> dict:
    cfg = load_config()
    seed, n_jobs = cfg["seed"], cfg["resources"]["n_jobs"]
    assert_no_leakage(MODEL_FEATURES)
    a = default_assumptions()
    df = load_cohort()
    manifest = json.loads((ARTIFACTS / "metadata" / "dataset_manifest.json").read_text())
    parts = {s: g.reset_index(drop=True) for s, g in df.groupby("split")}
    X = {s: build_features(clean_inputs(g[MODEL_INPUTS])) for s, g in parts.items()}
    y = {s: g["target"].to_numpy() for s, g in parts.items()}
    sel = (pd.to_datetime(parts["calib"]["issue_d"]) >= cfg["cohort"]["calib_select_start"]).to_numpy()
    log(f"rows: { {s: len(g) for s, g in parts.items()} }")

    preps = {lin: CreditPreprocessor(linear=lin).fit(X["train"]) for lin in (False, True)}
    Z = {lin: {s: p.transform(X[s]) for s in X} for lin, p in preps.items()}
    tune_sample = time_aware_sample(parts["train"], cfg["tuning"]["sample_rows"], seed).reset_index(drop=True)

    fitted, valid_rows, calib_rows, imbalance, tuning = {}, {}, [], [], {}
    for key, name in MODEL_NAMES.items():
        lin = key == "logistic_regression"
        z, names = Z[lin], preps[lin].feature_names_
        t0 = time.perf_counter()
        params, trials = tune(key, tune_sample, cfg)
        tune_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        model = make_model(key, names, seed, n_jobs, **params).fit(z["train"], y["train"])
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        raw = {s: pd_raw(model, z[s]) for s in ("train", "valid", "calib")}
        infer = (time.perf_counter() - t0) / sum(map(len, raw.values())) * 1e6
        tuning[key] = {"best_params": params, "tuning_seconds": round(tune_s, 1), "trials": trials}

        # Class imbalance: same model with class weights, judged on validation
        wm = make_model(key, names, seed, n_jobs, **params, **weight_params(key, y["train"])).fit(z["train"], y["train"])
        pw = pd_raw(wm, z["valid"])
        for variant, p in (("unweighted", raw["valid"]), ("class_weighted", pw)):
            e = M.evaluate(y["valid"], p, 0.5)
            imbalance.append({"model": name, "variant": variant, "roc_auc": e["roc_auc"], "pr_auc": e["pr_auc"],
                              "recall_at_0.5": e["recall"], "precision_at_0.5": e["precision"], "brier": e["brier"],
                              "mean_predicted_pd": e["mean_predicted_pd"],
                              "observed_default_rate": e["observed_default_rate"]})

        # Calibration: fit on October-November 2013, judge on December 2013
        cal = {}
        for m, C in CALIBRATORS.items():
            c = C().fit(raw["calib"][~sel], y["calib"][~sel])
            e = M.evaluate(y["calib"][sel], c.predict(raw["calib"][sel]), 0.5)
            cal[m] = e
            calib_rows.append({"model": name, "method": m, "brier": e["brier"], "log_loss": e["log_loss"],
                               "ece": e["ece"], "roc_auc": e["roc_auc"], "mean_predicted_pd": e["mean_predicted_pd"],
                               "observed_default_rate": e["observed_default_rate"]})
        # Isotonic must beat sigmoid by a real margin to justify ties and the loss of exact SHAP scaling
        method = min(("none", "sigmoid"), key=lambda m: cal[m]["log_loss"])
        if cal["isotonic"]["log_loss"] < cal[method]["log_loss"] - 5e-4:
            method = "isotonic"
        calibrator = CALIBRATORS[method]().fit(raw["calib"], y["calib"])
        pv = calibrator.predict(raw["valid"])
        months = pd.to_datetime(parts["valid"]["issue_d"]).dt.month.to_numpy()
        monthly = [roc_auc_score(y["valid"][months == m], raw["valid"][months == m]) for m in np.unique(months)]
        ev = M.evaluate(y["valid"], raw["valid"], M.ks_threshold(y["valid"], raw["valid"]))
        valid_rows[key] = {**ev, "train_roc_auc": float(roc_auc_score(y["train"], raw["train"])),
                           "calibrated_brier": cal[method]["brier"],
                           "expected_profit": profit_at_capacity(y["valid"], raw["valid"], parts["valid"], a),
                           "stability": float(roc_auc_score(y["train"], raw["train"]) - ev["roc_auc"] + np.std(monthly)),
                           "latency": infer, "explainability": EXPLAINABILITY[key]}
        fitted[key] = dict(model=model, calibrator=calibrator, method=method, raw=raw, fit_s=fit_s, infer=infer,
                           params=params, threshold=M.ks_threshold(y["valid"], pv), linear=lin)
        log(f"{name}: valid AUC {ev['roc_auc']:.4f} AP {ev['pr_auc']:.4f}, calibration {method}, "
            f"tune {tune_s:.0f}s fit {fit_s:.1f}s")

    valid = pd.DataFrame(valid_rows).T.astype(float)
    scores = score_models(valid, cfg["selection_weights"])
    best = scores["total"].idxmax()
    log(f"Selected on validation: {MODEL_NAMES[best]}")

    # The test set is opened only after the choice is locked.
    final, curves, cal_curves, thr = {}, {}, {}, {}
    for key, f in fitted.items():
        for split in ("test", "oot36"):
            f["raw"][split] = pd_raw(f["model"], Z[f["linear"]][split])
        final[key] = {}
        for s in ("valid", "calib", "test", "oot36"):
            p = f["calibrator"].predict(f["raw"][s])
            final[key][s] = M.evaluate(y[s], p, f["threshold"])
            final[key][s + "_uncalibrated"] = {k: M.evaluate(y[s], f["raw"][s], f["threshold"])[k]
                                               for k in ("brier", "log_loss", "ece", "mean_predicted_pd")}
        final[key] |= {"training_time_s": round(f["fit_s"], 2), "inference_us_per_row": round(f["infer"], 2),
                       "calibration_method": f["method"], "threshold": f["threshold"]}
        pt = f["calibrator"].predict(f["raw"]["test"])
        curves[key] = M.curve_points(y["test"], pt)
        cal_curves[key] = {"calibrated": M.calibration_table(y["test"], pt).to_dict("list"),
                           "uncalibrated": M.calibration_table(y["test"], f["raw"]["test"]).to_dict("list")}
        thr[key] = M.threshold_table(y["valid"], f["calibrator"].predict(f["raw"]["valid"])).to_dict("list")

    b = fitted[best]
    pt = b["calibrator"].predict(b["raw"]["test"])
    rng = np.random.default_rng(seed)
    boot = [M.evaluate(y["test"][i], pt[i], b["threshold"]) for i in
            (rng.integers(0, len(pt), len(pt)) for _ in range(200))]
    ci = {k: [float(np.percentile([e[k] for e in boot], q)) for q in (2.5, 97.5)]
          for k in ("roc_auc", "pr_auc", "ks", "brier")}
    save_outputs(locals())
    return {"selected": best, "test": final[best]["test"], "ci": ci}


def save_outputs(v: dict) -> None:
    cfg, b, best, parts, y = v["cfg"], v["b"], v["best"], v["parts"], v["y"]
    now = datetime.now(timezone.utc)
    version = f"{best}-{now:%Y%m%d.%H%M}"
    prep = v["preps"][b["linear"]]
    d = ARTIFACTS
    for folder in ("models", "preprocessing", "calibration"):
        for old in (d / folder).glob("*.joblib"):
            old.unlink()
    files = {"model": d / "models" / "final_model.joblib", "preprocessor": d / "preprocessing" / "preprocessor.joblib",
             "calibrator": d / "calibration" / "calibrator.joblib"}
    joblib.dump(b["model"], files["model"], compress=3)
    joblib.dump(prep, files["preprocessor"], compress=3)
    joblib.dump(b["calibrator"], files["calibrator"], compress=3)

    pv = b["calibrator"].predict(b["raw"]["valid"])
    thresholds = policy_thresholds(y["valid"], pv, parts["valid"], v["a"]) | {"classification": b["threshold"]}
    Xtr = v["X"]["train"]
    meta = {
        "model_version": version, "model_key": best, "model_name": MODEL_NAMES[best],
        "trained_at": now.isoformat(timespec="seconds"), "preprocessing_version": PREP_VERSION,
        "calibration_method": b["method"],
        "calibrator": {k.rstrip("_"): val for k, val in vars(b["calibrator"]).items() if isinstance(val, float)},
        "hyperparameters": b["params"], "seed": cfg["seed"], "features": MODEL_FEATURES, "inputs": MODEL_INPUTS,
        "encoded_features": list(prep.feature_names_), "thresholds": thresholds,
        "cohort_fingerprint": v["manifest"]["cohort_fingerprint_sha256"],
        "records": {s: len(g) for s, g in parts.items()},
        "outcome_definition": "Charged Off (1) versus Fully Paid (0) over the full contract, mature vintages only",
        "domain": {"numeric": {c: {"min": float(Xtr[c].min()), "max": float(Xtr[c].max()),
                                   "p001": float(Xtr[c].quantile(.001)), "p999": float(Xtr[c].quantile(.999)),
                                   "median": float(Xtr[c].median()), "missing_rate": float(Xtr[c].isna().mean())}
                               for c in Xtr if Xtr[c].dtype != object},
                   "categories": {c: Xtr[c].value_counts(normalize=True).to_dict() for c in ("home_ownership", "purpose")}},
        "files": {k: {"path": p.relative_to(ARTIFACTS.parent).as_posix(), "sha256": sha256(p),
                      "bytes": p.stat().st_size} for k, p in files.items()},
    }
    dump = lambda name, obj: (d / name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")  # noqa: E731
    dump("metadata/model_metadata.json", meta)
    dump("metrics/model_comparison.json", {MODEL_NAMES[k]: x for k, x in v["final"].items()})
    dump("metrics/selection.json", {
        "weights": cfg["selection_weights"], "selected": MODEL_NAMES[best],
        "validation": {MODEL_NAMES[k]: r for k, r in v["valid"].to_dict("index").items()},
        "scores": {MODEL_NAMES[k]: r for k, r in v["scores"].to_dict("index").items()}})
    dump("metrics/curves.json", {MODEL_NAMES[k]: x for k, x in v["curves"].items()})
    dump("metrics/calibration_curves.json", {MODEL_NAMES[k]: x for k, x in v["cal_curves"].items()})
    dump("metrics/threshold_analysis.json", {MODEL_NAMES[k]: x for k, x in v["thr"].items()})
    dump("metrics/test_confidence_intervals.json", v["ci"])
    dump("metrics/tuning.json", {MODEL_NAMES[k]: x for k, x in v["tuning"].items()})
    pd.DataFrame(v["imbalance"]).to_csv(d / "metrics" / "class_imbalance.csv", index=False)
    pd.DataFrame(v["calib_rows"]).to_csv(d / "metrics" / "calibration_comparison.csv", index=False)

    r = meta["records"]
    for key, f in v["fitted"].items():
        log_experiment({
            "experiment_id": f"{key}-{now:%Y%m%d.%H%M}", "model_name": MODEL_NAMES[key], "variant": "tuned, unweighted",
            "dataset_version": v["manifest"]["kaggle_id"] + " (" + v["manifest"]["ingestion"]["source"] + ")",
            "dataset_fingerprint": meta["cohort_fingerprint"], "training_date": meta["trained_at"],
            "train_records": r["train"], "valid_records": r["valid"], "calib_records": r["calib"],
            "test_records": r["test"], "features": MODEL_FEATURES, "hyperparameters": f["params"],
            "metrics": {s: v["final"][key][s] for s in ("valid", "test", "oot36")},
            "training_time_s": round(f["fit_s"], 2), "random_seed": cfg["seed"],
            "artifact_location": meta["files"]["model"]["path"] if key == best else "not shipped (retrain with scripts/train_models.py)",
            "preprocessing_version": PREP_VERSION, "calibration_method": f["method"],
            "thresholds": thresholds if key == best else {"classification": f["threshold"]}, "selected": int(key == best)})
    # Test and later-window predictions stay local and feed the evaluation artifacts.
    for s in ("test", "oot36", "valid"):
        parts[s][["id", "issue_d", "target", "int_rate", *MODEL_INPUTS]].assign(
            pd=b["calibrator"].predict(b["raw"][s])).to_parquet(d.parent / "data" / "processed" / f"scored_{s}.parquet")


def policy_thresholds(y, p, d: pd.DataFrame, a) -> dict:
    """Read policy cut-offs off the validation window.

    Each policy accepts the largest PD cut-off whose approved loans had an observed charge-off rate at or
    below its target. Risk bands are fixed at 10% and 20%, either side of the 15.6% validation default rate.
    """
    grid = np.round(np.arange(0.04, 0.60, 0.005), 3)
    rate = np.array([y[p <= c].mean() if (p <= c).any() else 0 for c in grid])
    base = float(y.mean())
    cut = lambda target: float(grid[rate <= target].max())  # noqa: E731
    targets = {"conservative": 0.50 * base, "balanced": 0.70 * base, "aggressive": 0.88 * base}
    curve = pd.DataFrame({"max_pd": grid, "approval_rate": [(p <= c).mean() for c in grid],
                          "observed_charge_off_rate": rate,
                          "simulated_profit_per_100": [
                              100 * outcome_profit(y[p <= c], d["loan_amnt"][p <= c], d["term"][p <= c], a,
                                                   d["int_rate"][p <= c]).sum() / d["loan_amnt"].sum()
                              if (p <= c).any() else 0 for c in grid]})
    curve.to_csv(ARTIFACTS / "metrics" / "policy_curve_validation.csv", index=False)
    return {"policy_max_pd": {k: cut(t) for k, t in targets.items()}, "policy_targets": targets,
            "risk_bands": {"low_max": 0.10, "medium_max": 0.20}, "validation_default_rate": base}
