"""Artifacts, prediction, calibration, explanation and saved metrics."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.calibration.calibrators import CALIBRATORS
from src.evaluation import metrics as M
from src.explainability import shap_engine
from src.features.schema import MODEL_INPUTS, MONOTONE
from src.inference.predictor import ArtifactsUnavailable, Predictor
from src.models.zoo import MODEL_NAMES
from src.utils.config import ARTIFACTS, ROOT
from src.utils.experiments import COLUMNS, load_experiments


def test_probabilities_are_bounded(predictor, sample):
    p = predictor.predict_pd(sample)
    assert len(p) == len(sample) and ((p > 0) & (p < 1)).all() and p.std() > .03


def test_prediction_ignores_row_order_and_batch_size(predictor, sample):
    p = predictor.predict_pd(sample)
    assert np.allclose(p[::-1], predictor.predict_pd(sample.iloc[::-1]))
    assert np.isclose(p[7], predictor.predict_pd(sample.iloc[[7]])[0])


def test_interest_rate_never_changes_the_prediction(predictor, customer):
    d = pd.DataFrame([customer, {**customer, "int_rate": 30.0}])
    assert np.ptp(predictor.predict_pd(d)) == 0


@pytest.mark.parametrize("col,values", [("fico_score", [665, 700, 740, 790]), ("dti", [5, 15, 25, 34]), ("loan_amnt", [5000, 12000, 20000, 34000]), ("inq_last_6mths", [0, 1, 3, 6])])
def test_risk_moves_in_the_constrained_direction(predictor, customer, col, values):
    p = predictor.predict_pd(pd.DataFrame([{**customer, col: v} for v in values]))
    assert (MONOTONE[col] * np.diff(p) >= -1e-12).all() and abs(p[-1] - p[0]) > 0


def _copy(tmp_path):
    shutil.copytree(ARTIFACTS, tmp_path / "artifacts")
    return tmp_path / "artifacts"


def test_missing_model_disables_prediction(tmp_path):
    a = _copy(tmp_path)
    (a / "models" / "final_model.joblib").unlink()
    with pytest.raises(ArtifactsUnavailable, match="Missing model file"):
        Predictor.load(a)
    with pytest.raises(ArtifactsUnavailable, match="No trained model"):
        Predictor.load(tmp_path / "nothing")


def test_tampered_model_is_rejected(tmp_path):
    a = _copy(tmp_path)
    with open(a / "calibration" / "calibrator.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(ArtifactsUnavailable, match="checksum"):
        Predictor.load(a)


def test_artifact_manifest_matches_files():
    from src.utils.config import sha256
    m = json.loads((ARTIFACTS / "metadata" / "artifact_manifest.json").read_text())
    assert len(m) > 40
    for path, info in m.items():
        assert sha256(ROOT / path) == info["sha256"], path


def test_calibrators_are_monotone_and_improve_a_distorted_score():
    rng = np.random.default_rng(1)
    true = rng.beta(2, 9, 20000)
    y, p = (rng.random(20000) < true).astype(int), np.clip(true * 2, .001, .999)
    for k in ("sigmoid", "isotonic"):
        c = CALIBRATORS[k]().fit(p[:10000], y[:10000])
        q = c.predict(p[10000:])
        assert M.expected_calibration_error(y[10000:], q) < .25 * M.expected_calibration_error(y[10000:], p[10000:])
        assert (np.diff(c.predict(np.linspace(.01, .99, 50))) >= -1e-12).all()


def test_shap_adds_up_to_the_displayed_probability(predictor, sample):
    c, base = shap_engine.explain(predictor, sample.head(200))
    if predictor.calibrator.method == "isotonic":
        pytest.skip("isotonic calibration has no exact additive form")
    p = 1 / (1 + np.exp(-(base + c.sum(axis=1))))
    assert np.allclose(p, predictor.predict_pd(sample.head(200)), atol=1e-6)


def test_native_shap_matches_the_shap_library(predictor, sample):
    shap = pytest.importorskip("shap")
    if predictor.meta["model_key"] not in ("catboost", "lightgbm", "xgboost"):
        pytest.skip("compares the boosting libraries' built-in TreeSHAP")
    Z = predictor.encode(sample.head(50))
    ours, base = shap_engine._raw_shap(predictor, Z)
    e = shap.TreeExplainer(predictor.model)
    theirs = np.asarray(e.shap_values(Z))
    assert np.allclose(ours, theirs, atol=1e-5) and np.allclose(base, np.ravel(e.expected_value)[-1], atol=1e-5)


def test_explanation_uses_the_applicants_own_values(predictor, customer):
    d = shap_engine.drivers(predictor, pd.DataFrame([{**customer, "fico_score": 668, "inq_last_6mths": 5}]))[0]
    text = {x["feature"]: x["value"] for x in d["increasing"]}
    assert text.get("fico_score") == "668" or text.get("inq_last_6mths") == "5"
    assert all(x["contribution"] > 0 for x in d["increasing"]) and all(x["contribution"] < 0 for x in d["reducing"])


def test_metrics_against_hand_calculation():
    y, p = np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])
    m = M.evaluate(y, p, .38)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1) and m["accuracy"] == .5
    assert m["roc_auc"] == .75 and m["gini"] == .5 and m["ks"] == .5
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))


def test_saved_metrics_are_complete_and_consistent():
    c = json.loads((ARTIFACTS / "metrics" / "model_comparison.json").read_text())
    sel = json.loads((ARTIFACTS / "metrics" / "selection.json").read_text())
    assert set(c) == set(MODEL_NAMES.values())
    for m in c.values():
        t = m["test"]
        assert t["tp"] + t["fp"] + t["tn"] + t["fn"] == t["loans"] and t["gini"] == pytest.approx(2 * t["roc_auc"] - 1)
        assert .5 < t["roc_auc"] < .8                    # higher would suggest leakage
    assert sel["selected"] == max(sel["scores"], key=lambda k: sel["scores"][k]["total"]) and sum(sel["weights"].values()) == pytest.approx(1)


def test_experiment_history(predictor):
    e = load_experiments()
    assert list(e.columns) == COLUMNS and len(e) >= 6 and e["selected"].sum() >= 1
    assert predictor.version in set(e.loc[e["selected"] == 1, "experiment_id"])


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "scored_test.parquet").exists(), reason="needs scored test loans, which are not shipped")
def test_shipped_model_reproduces_the_reported_test_metrics(predictor):
    d = pd.read_parquet(ROOT / "data" / "processed" / "scored_test.parquet")
    p = predictor.predict_pd(d[MODEL_INPUTS])
    saved = json.loads((ARTIFACTS / "metrics" / "model_comparison.json").read_text())[predictor.name]["test"]
    e = M.evaluate(d["target"], p, saved["threshold"])
    for k in ("roc_auc", "pr_auc", "brier", "tp", "fp"):
        assert e[k] == pytest.approx(saved[k])


@pytest.mark.parametrize("key", ["random_forest", "decision_tree", "logistic_regression"])
def test_other_winners_can_be_explained(predictor, sample, key):
    """The app must still explain itself if retraining selects a different model."""
    pytest.importorskip("shap")
    from types import SimpleNamespace

    from src.inference.predictor import Predictor as P
    from src.models.zoo import make_model
    from src.preprocessing.pipeline import CreditPreprocessor
    X = predictor.features(sample)
    y = (predictor.predict_pd(sample) > .16).astype(int)
    prep = CreditPreprocessor(linear=key == "logistic_regression").fit(X)
    kw = {"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 30} if key == "random_forest" else {"max_depth": 4, "min_samples_leaf": 30} if key == "decision_tree" else {}
    m = make_model(key, prep.feature_names_, **kw).fit(prep.transform(X), y)
    cal = SimpleNamespace(method="none", predict=lambda p: p)
    q = P(m, prep, cal, {**predictor.meta, "model_key": key, "encoded_features": list(prep.feature_names_)})
    c, base = shap_engine.explain(q, sample.head(40))
    z = np.clip(base + c.sum(axis=1), -13.8, 13.8)
    assert np.allclose(1 / (1 + np.exp(-z)), np.clip(q.predict_raw(sample.head(40)), 1e-6, 1 - 1e-6), atol=1e-4)
