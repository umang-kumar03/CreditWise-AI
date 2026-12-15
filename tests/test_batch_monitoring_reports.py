"""Column mapping, CSV validation, drift, outcomes and report files."""
import io
import zipfile

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.explainability import shap_engine
from src.features.schema import FEATURE_LABELS
from src.inference.assessment import assess
from src.inference.mapping import apply_mapping, missing_required, suggest_mapping
from src.inference.validation import validate
from src.monitoring import drift, outcomes
from src.policies.engine import compare_policies
from src.portfolio.intelligence import GROUPS, kpis, segments
from src.portfolio.stress import run_stress
from src.reporting import excel, pdf, powerbi
from src.utils.config import ROOT
from ui.batch_assessment import read_csv

S = ROOT / "data" / "samples"


def test_alias_mapping():
    m = {s.source: (s.target, s.status) for s in suggest_mapping(["Salary", "Yearly_Income", "Requested_Amount", "Job_Experience", "CreditScore", "Branch"])}
    assert m["Salary"] == ("annual_inc", "matched") and m["Yearly_Income"][0] is None     # one source per target
    assert m["Requested_Amount"] == ("loan_amnt", "matched") and m["Job_Experience"] == ("emp_length", "matched")
    assert m["CreditScore"] == ("fico_score", "matched") and m["Branch"][1] == "ignored"


def test_risky_mappings_need_confirmation():
    s = {x.source: x for x in suggest_mapping(["Monthly_Income", "CIBIL_Score", "loan_amout", "default_probability", "loan_status"])}
    assert s["Monthly_Income"].status == "confirm" and s["CIBIL_Score"].status == "confirm" and s["loan_amout"].status == "confirm"
    assert s["default_probability"].status == "ignored" and s["loan_status"].status == "ignored"


def test_monthly_income_is_converted_only_on_request():
    d = pd.DataFrame({"Pay": ["5,000"]})
    assert apply_mapping(d, {"Pay": "annual_inc"}, True)["annual_inc"][0] == 60000
    assert apply_mapping(d, {"Pay": "annual_inc"})["annual_inc"][0] == "5,000"


def test_two_columns_for_one_field_is_an_error():
    with pytest.raises(ValueError):
        apply_mapping(pd.DataFrame({"a": [1], "b": [2]}), {"a": "dti", "b": "dti"})


def test_missing_required_columns():
    m = missing_required({"x": "annual_inc"})
    assert "loan_amnt" in m["critical"] and "mort_acc" in m["imputable"]


def test_renamed_columns_give_identical_predictions(predictor, assumptions, policies):
    raw = read_csv((S / "synthetic_100_other_column_names.csv").read_bytes())
    sug = suggest_mapping(raw.columns)
    assert not [s for s in sug if s.status == "confirm"]
    out, v = assess(predictor, apply_mapping(raw, {s.source: s.target for s in sug}), assumptions, policies["Balanced"])
    from src.data.samples import generate
    assert len(out) == 100 and np.allclose(out["predicted_pd"], predictor.predict_pd(generate(100, 23)))


def test_error_file_separates_bad_rows(predictor, assumptions, policies):
    out, v = assess(predictor, read_csv((S / "synthetic_25_with_errors.csv").read_bytes()), assumptions, policies["Balanced"])
    text = " | ".join(v.invalid["problem"])
    assert v.summary["invalid_rows"] == 4 and len(out) == 21
    for t in ("Annual Income: outside", "Credit Score: outside", "Loan Amount: not a number", "Customer ID: duplicate"):
        assert t in text
    r = out.set_index("customer_id")
    assert r.loc["SYN-00011", "policy_status"] == "Additional information required" and r.loc["SYN-00013", "policy_status"] == "Outside supported model domain"
    assert "unsupported" in r.loc["SYN-00015", "notes"]


def test_unit_warnings(sample):
    d = sample.head(50).copy()
    d["revol_util"], d["annual_inc"] = d["revol_util"] / 100, d["annual_inc"] / 12
    w = " ".join(validate(d).column_warnings)
    assert "multiply by 100" in w and "monthly" in w


@pytest.mark.parametrize("data", [b"", b"a,b\n", b"\xff\xfe\x00\x01", b"only\n1\n2\n"])
def test_unreadable_files_give_a_plain_error(data):
    with pytest.raises(ValueError):
        read_csv(data)


def test_semicolon_and_bom_files_are_read():
    d = read_csv("﻿annual_inc;loan_amnt\n50000;1000\n".encode())
    assert list(d.columns) == ["annual_inc", "loan_amnt"]


def test_individual_and_batch_agree(predictor, assumptions, policies, sample, batch):
    one, _ = assess(predictor, sample.iloc[[41]], assumptions, policies["Balanced"])
    for c in ("predicted_pd", "expected_credit_loss", "expected_profit"):
        assert one[c].iloc[0] == pytest.approx(batch[c].iloc[41], rel=1e-12)
    assert one["policy_status"].iloc[0] == batch["policy_status"].iloc[41]


def test_ten_thousand_rows(predictor, assumptions, policies):
    d = pd.read_csv(S / "synthetic_10000_customers.csv")
    assert len(assess(predictor, d, assumptions, policies["Balanced"])[0]) == 10000


def test_segments_add_up(batch):
    k = kpis(batch)
    for g in GROUPS:
        t = segments(batch, g)
        assert t["customers"].sum() == len(batch) and t["expected_profit"].sum() == pytest.approx(k["expected_profit"])


def test_psi_formula():
    assert drift.psi([.5, .5], [.5, .5]) == 0
    assert drift.psi([.5, .5], [.8, .2]) == pytest.approx(.3 * np.log(1.6) - .3 * np.log(.4))


def test_drift_is_quiet_on_similar_data_and_loud_on_shifted_data(batch):
    assert drift.detect(batch)["severe"] == 0
    r = drift.detect(batch.assign(annual_inc=batch["annual_inc"] * 2.5, emp_length=np.nan, purpose="spaceship"))
    t = r["table"].set_index("feature")
    assert t.loc["annual_inc", "severity"] == "Severe" and any("not seen in training" in a for a in r["alerts"]) and any("Employment" in a for a in r["alerts"])
    assert "Review the model" in r["recommendation"]


def test_small_batches_are_flagged_as_unreliable(batch):
    assert not drift.detect(batch.head(10))["reliable"]


@pytest.fixture(scope="module")
def history(predictor):
    if not (S / "historical_holdout_1000.csv").exists():
        pytest.skip("Private historical evaluation files are excluded from public distribution")
    h = pd.read_csv(S / "historical_holdout_1000.csv")
    return h.assign(predicted_pd=predictor.predict_pd(h), model_version=predictor.version), pd.read_csv(S / "historical_holdout_1000_outcomes.csv")


REF = {"roc_auc": .677}


def test_outcome_evaluation_on_real_loans(history):
    r = outcomes.evaluate_outcomes(*history, .16, REF)
    assert r["matched"] == 1000 and .6 < r["metrics"]["roc_auc"] < .75
    assert r["metrics"]["observed_default_rate"] == pytest.approx((history[1]["actual_outcome"] == "Charged Off").mean())


def test_degraded_model_triggers_review(history):
    p, o = history
    r = outcomes.evaluate_outcomes(p.assign(predicted_pd=p["predicted_pd"] * .3), o, .16, REF)
    assert r["signals"] and "recalibration" in r["recommendation"]


def test_outcome_errors(history):
    p, o = history
    with pytest.raises(ValueError, match="Missing columns"):
        outcomes.evaluate_outcomes(p, o.drop(columns="outcome_date"), .16, REF)
    with pytest.raises(ValueError, match="at least 30"):
        outcomes.evaluate_outcomes(p, o.head(5), .16, REF)
    with pytest.raises(ValueError, match="more than one model version"):
        outcomes.evaluate_outcomes(p.assign(model_version=["a"] * 500 + ["b"] * 500), o, .16, REF)
    d, notes = outcomes.parse_outcomes(o.assign(actual_outcome=["Current"] + list(o["actual_outcome"][1:])))
    assert len(d) == 999 and "final outcome" in notes[0]


def _text(data):
    pypdf = pytest.importorskip("pypdf")
    return " ".join(" ".join(p.extract_text().split()) for p in pypdf.PdfReader(io.BytesIO(data)).pages)


def test_individual_pdf_contains_the_results(predictor, batch, assumptions):
    r = batch.iloc[0]
    d = shap_engine.drivers(predictor, batch.iloc[[0]])[0]
    t = _text(pdf.individual_report(r, d, shap_engine.plain_language(d, r["predicted_pd"], .156), assumptions.to_dict(), predictor.meta, FEATURE_LABELS, "calibrated log-odds"))
    for x in (r["customer_id"], f"{r['predicted_pd']:.1%}", r["policy_status"], predictor.version, f"${r['expected_credit_loss']:,.0f}", "Loss given default", "qualified person"):
        assert x in t, x


def test_portfolio_pdf_contains_the_results(predictor, batch, assumptions, policies, sample):
    v = validate(sample, predictor.meta["domain"])
    t = _text(pdf.portfolio_report(batch, v.summary, [], assumptions.to_dict(), predictor.meta, compare_policies(batch, policies.values()), None, None, run_stress(batch, assumptions),
                                   drift.detect(batch)))
    for x in ("Executive summary", "Management recommendations", "Severe downturn", "Conservative", f"${kpis(batch)['expected_credit_loss']:,.0f}"):
        assert x in t, x


def test_excel_report_opens_and_blocks_formulas(batch):
    d = batch.head(3).assign(customer_id=["=1+1", "+cmd", "ok"])
    wb = openpyxl.load_workbook(io.BytesIO(excel.workbook({"Results": excel.results_table(d)}, ["note"])))
    assert wb["Results"]["A2"].value == "'=1+1" and wb["Results"]["A2"].data_type == "s" and wb["Results"]["A4"].value == "ok"


def test_csv_export_round_trips_for_monitoring(batch):
    d = pd.read_csv(io.BytesIO(excel.to_csv(batch)))
    assert {"Customer ID", "Default probability", "Model version"} <= set(d) and np.allclose(d["Default probability"], batch["predicted_pd"])


def test_powerbi_tables(batch, policies, assumptions):
    t = powerbi.build_tables(batch, compare_policies(batch, policies.values()), None, run_stress(batch, assumptions))
    assert "optimization_results" not in t                  # not run, so not invented
    f = t["fact_customer_assessment"]
    assert f["customer_id"].is_unique and set(f["risk_category"]) <= set(t["dim_risk_category"]["risk_category"])
    assert set(zipfile.ZipFile(io.BytesIO(powerbi.to_zip(t))).namelist()) == {f"{k}.csv" for k in t}
    assert {p.stem for p in (ROOT / "powerbi" / "data").glob("*.csv")} == set(powerbi.TABLES)


def test_monitoring_identity_and_probability_checks(batch):
    p = batch.head(50).copy()
    o = pd.DataFrame({"customer_id": p.customer_id, "actual_outcome": np.arange(50) % 2,
                      "outcome_date": "2019-03-01", "evaluation_horizon_months": p.term})
    with pytest.raises(ValueError, match="unique"):
        outcomes.evaluate_outcomes(pd.concat([p, p]), o, .16, REF)
    with pytest.raises(ValueError, match="reference"):
        outcomes.evaluate_outcomes(p, o, .16, REF, expected_version="another")
    with pytest.raises(ValueError, match="versions differ"):
        outcomes.evaluate_outcomes(p, o.assign(model_version="another"), .16, REF)
    with pytest.raises(ValueError, match="between"):
        outcomes.evaluate_outcomes(p.assign(predicted_pd=1.1), o, .16, REF)
