"""Runs the real Streamlit script with AppTest."""
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.features.schema import MODEL_INPUTS
from src.inference.predictor import ArtifactsUnavailable, Predictor
from src.utils.config import ROOT
from ui.header import MODES

TECH = ["dataset", "eda", "models", "eval", "calib", "xai", "fair", "exp", "outcomes", "pbi", "about"]
BATCH = ["pf_intel", "pf_policy", "pf_opt", "pf_stress", "pf_compare", "pf_drift", "pf_reports"]


@pytest.fixture
def app():
    import streamlit as st
    st.cache_resource.clear()
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not a.exception
    return a


def press(a, key):
    a.button(key=key).click()
    a.run()
    assert not a.exception, a.exception
    return a


def predict(a):
    return press(a, "btn_predict")


def demo(a, index=1):
    a.session_state["mode"] = MODES[1]
    a.run()
    a.selectbox(key="k_bat_sample").select_index(index)
    a.run()
    press(a, "btn_demo")
    return press(a, "btn_analyze")


def html(a):
    return " ".join(str(x.proto.body) for x in a.get("html"))


def test_starts_simple(app):
    assert app.session_state["mode"] == MODES[0] and len(app.sidebar) == 0
    assert "CreditWise AI" in html(app) and "Prediction Result" not in html(app)
    assert not (ROOT / "pages").exists()


def test_form_covers_every_model_input(app):
    keys = {w.key for kind in (app.number_input, app.selectbox, app.text_input) for w in kind}
    assert {f"k_ind_{c}" for c in MODEL_INPUTS} <= keys
    assert not any("pd" in k and k.startswith("k_ind_") for k in keys)


def test_prediction_matches_the_shared_engine(app, predictor):
    predict(app)
    r = app.session_state["ind_scored"]
    assert np.allclose(r["predicted_pd"], predictor.predict_pd(r)) and f"{r['predicted_pd'][0]:.1%}" in html(app) and predictor.name in html(app)


def test_changed_inputs_hide_the_old_result(app):
    predict(app)
    app.number_input(key="k_ind_annual_inc").set_value(50000.0).run()
    assert "Prediction Result" not in html(app) and any("changed" in i.value for i in app.info)
    assert "Prediction Result" in html(predict(app))


def test_assumptions_change_dollars_but_not_risk(app):
    predict(app)
    before, pd_ = html(app), app.session_state["ind_scored"]["predicted_pd"][0]
    app.number_input(key="k_ind_a_lgd36").set_value(90.0).run()
    assert app.session_state["ind_scored"]["predicted_pd"][0] == pd_ and html(app) != before and "Prediction Result" in html(app)


def test_individual_sections_keep_the_result(app):
    predict(app)
    for k in ("ind_shap", "ind_whatif", "ind_rates", "ind_fin", "ind_report"):
        app.session_state[f"x_{k}"] = True
        app.run()
        assert not app.exception and "Prediction Result" in html(app)
    v0 = app.session_state["ind_scored"]["predicted_pd"][0]
    app.number_input(key="k_wi_loan").set_value(8000.0).run()
    assert not app.exception and app.session_state["ind_scored"]["predicted_pd"][0] == v0
    assert "pts" in app.metric[0].delta


def test_reset_clears_the_individual_result(app):
    app.number_input(key="k_ind_dti").set_value(30.0).run()
    press(predict(app), "btn_reset_ind")
    assert "ind_scored" not in app.session_state and app.number_input(key="k_ind_dti").value == 18.0


def test_no_batch_results_before_analysis(app):
    app.session_state["mode"] = MODES[1]
    app.run()
    assert not app.exception and "Portfolio Summary" not in html(app)


def test_batch_run_and_every_section(app):
    demo(app)
    assert len(app.session_state["bat_scored"]) == 100 and "Portfolio Summary" in html(app)
    for k in BATCH:
        app.session_state[f"x_{k}"] = True
        app.run()
        assert not app.exception, (k, app.exception)
        assert len(app.session_state["bat_scored"]) == 100
    press(app, "btn_optimize")
    r = app.session_state["bat_opt"]["result"]
    assert r["feasible"] and r["capital_allocated"] <= app.number_input(key="k_opt_budget").value


def test_policy_change_keeps_predictions_and_drops_the_stale_solution(app):
    demo(app)
    app.session_state["x_pf_opt"] = True
    press(app.run(), "btn_optimize")
    before = app.session_state["bat_scored"]["predicted_pd"].copy()
    app.selectbox(key="k_bat_a_policy").set_value("Conservative").run()
    assert not app.exception and app.session_state["bat_scored"]["predicted_pd"].equals(before) and "bat_opt" not in app.session_state


def test_budget_change_keeps_predictions(app):
    demo(app)
    app.session_state["x_pf_opt"] = True
    app.run()
    before = app.session_state["bat_scored"]
    app.number_input(key="k_opt_budget").set_value(250000.0).run()
    press(app, "btn_optimize")
    assert app.session_state["bat_scored"].equals(before) and app.session_state["bat_opt"]["result"]["capital_allocated"] <= 250000


def test_replacing_and_removing_a_file_clears_results(app):
    demo(app, 1)
    app.selectbox(key="k_bat_sample").select_index(0).run()
    press(app, "btn_demo")
    assert "bat_scored" not in app.session_state and len(app.session_state["bat_file"]["df"]) == 10
    press(app, "btn_remove")
    assert "bat_file" not in app.session_state and "Data Validation Summary" not in html(app)


def test_modes_keep_separate_results(app):
    predict(app)
    one = app.session_state["ind_scored"].copy()
    demo(app, 0)
    assert "Prediction Result" not in html(app)
    app.session_state["mode"] = MODES[0]
    app.run()
    assert "Prediction Result" in html(app) and app.session_state["ind_scored"].equals(one) and len(app.session_state["bat_scored"]) == 10
    assert "Portfolio Summary" not in html(app)


def test_form_values_survive_a_mode_switch(app):
    app.number_input(key="k_ind_dti").set_value(27.0).run()
    for m in (MODES[1], MODES[0]):
        app.session_state["mode"] = m
        app.run()
    assert app.number_input(key="k_ind_dti").value == 27.0


def test_sessions_are_isolated(app):
    predict(app)
    other = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert "ind_scored" not in other.session_state


def test_file_with_errors_and_files_with_other_names(app):
    demo(app, 5)
    assert len(app.session_state["bat_validation"].invalid) == 4
    demo(app, 4)
    assert len(app.session_state["bat_scored"]) == 100


@pytest.mark.parametrize("key", TECH)
def test_technical_sections(app, key):
    app.session_state[f"x_tech_{key}"] = True
    app.run()
    assert not app.exception, app.exception
    if key == "outcomes":
        press(app, "btn_out_demo")
        assert "Matched outcomes" in html(app)


def test_prediction_is_disabled_without_a_model(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()

    def fail(*a, **k):
        raise ArtifactsUnavailable("No trained model found. Run scripts/train_models.py first.")
    monkeypatch.setattr(Predictor, "load", fail)
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not a.exception and a.button(key="btn_predict").disabled and "switched off" in a.error[0].value
    st.cache_resource.clear()


def test_uploader_native_remove_invalidates_portfolio(app, monkeypatch):
    from types import SimpleNamespace

    from ui import batch_assessment, state
    session = {"upload": None, "bat_file": {}, **dict.fromkeys(state.BATCH_RESULT_KEYS, True)}
    fake = SimpleNamespace(session_state=session)
    monkeypatch.setattr(batch_assessment, "st", fake)
    monkeypatch.setattr(state, "st", fake)
    batch_assessment._upload_changed("upload")
    assert session == {"upload": None}


def test_missing_columns_use_plain_currency_labels(app):
    import pandas as pd
    app.session_state["mode"] = MODES[1]
    app.session_state["bat_file"] = {"id": "bad", "name": "bad.csv", "demo": False, "df": pd.DataFrame({"foo": [1], "bar": [2]})}
    app.run()
    assert not app.exception
    assert "Annual Income (USD), Loan Amount (USD)" in app.error[0].value
