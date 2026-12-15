"""Schema, leakage, ingestion, splitting and preprocessing."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from src.data import cohort, ingest, samples
from src.data.cohort import assign_split, time_aware_sample
from src.features import schema
from src.features.engineering import build_features, clean_inputs, fico_band_midpoint, parse_emp_length, parse_number
from src.preprocessing.pipeline import CreditPreprocessor
from src.utils.config import ARTIFACTS, load_config


def raw_csv(path, rows):
    """A tiny file with the original Lending Club column names and text formats."""
    base = {"id": "1", "issue_d": "Dec-2013", "loan_status": "Fully Paid", "loan_amnt": "10000", "term": " 36 months", "int_rate": " 13.99%", "installment": "341.7",
            "grade": "C", "emp_length": "10+ years", "home_ownership": "RENT", "annual_inc": "55000", "dti": "5.91", "earliest_cr_line": "Aug-2003", "fico_range_low": "675",
            "open_acc": "7", "pub_rec": "0", "revol_util": "29.7%", "last_pymnt_d": "Jan-2017", "purpose": "debt_consolidation", "delinq_2yrs": "0", "inq_last_6mths": "1",
            "revol_bal": "2765", "total_acc": "13", "mort_acc": "1", "pub_rec_bankruptcies": "0", "total_rec_prncp": "10000", "total_rec_int": "2200", "recoveries": "0",
            "collection_recovery_fee": "0"}
    with gzip.open(path, "wt") as f:
        pd.DataFrame([{**base, **r} for r in rows]).to_csv(f, index=False)


@pytest.fixture
def ingested(tmp_path):
    f = tmp_path / "accepted.csv.gz"
    raw_csv(f, [{"id": "1"}, {"id": "2", "loan_status": "Charged Off"}, {"id": "3", "loan_status": "Current"},
                {"id": "4", "term": " 60 months", "issue_d": "Jun-2015"}, {"id": "5", "term": " 36 months", "issue_d": "Jun-2015"},
                {"id": "6", "issue_d": "Jun-2017"}, {"id": "Total amount funded", "loan_status": None, "issue_d": None}])
    con = ingest.connect(":memory:")
    return con, ingest.ingest_kaggle(con, f)


def test_kaggle_ingestion_parses_original_formats(ingested):
    con, info = ingested
    assert info["raw_rows"] == 7 and ingest.rows(con, "select count(*) from loans")[0][0] == 6
    r = con.execute("select * from loans where id = 1").df().iloc[0]
    assert (r["term"], r["int_rate"], r["revol_util"]) == (36, 13.99, 29.7)


def test_cohort_keeps_only_mature_terminal_loans(ingested):
    d = cohort.build_cohort(ingested[0])
    assert set(d["id"]) == {1, 2, 5}                     # current, immature 60-month and 2017 loans are out
    assert d.set_index("id")["target"].to_dict() == {1: 0, 2: 1, 5: 0}
    assert d.set_index("id").loc[1, "credit_history_months"] == 124


def test_no_leakage_in_schema():
    schema.assert_no_leakage(schema.MODEL_FEATURES)
    for c in ("total_pymnt", "recoveries", "last_fico_range_high", "loan_status", "int_rate", "grade", "id"):
        with pytest.raises(ValueError):
            schema.assert_no_leakage([*schema.MODEL_FEATURES, c])


def test_schema_size_and_saved_model_match(predictor):
    assert 15 <= len(schema.MODEL_FEATURES) <= 25
    assert predictor.meta["features"] == schema.MODEL_FEATURES
    assert not any(b in n for n in predictor.meta["encoded_features"] for b in ("pymnt", "recover", "grade", "int_rate"))


def test_split_is_chronological_and_exhaustive():
    d = pd.Series(pd.date_range("2012-01-01", "2015-12-01", freq="MS"))
    s = assign_split(d)
    order = [cohort.SPLITS.index(x) for x in s]
    assert order == sorted(order) and set(s) == set(cohort.SPLITS)
    c = load_config()["cohort"]
    assert s[d == "2013-06-01"].item() == "train" and s[d == "2013-07-01"].item() == "valid"
    assert c["train_end"] < c["valid_end"] < c["calib_end"] < c["test_end"] < c["oot_end"]


def test_manifest_windows_do_not_overlap():
    m = json.loads((ARTIFACTS / "metadata" / "dataset_manifest.json").read_text())["splits"]
    assert all(a["last_issue"] < b["first_issue"] for a, b in zip(m, m[1:]))


def test_time_aware_sampling_keeps_vintages_and_outcomes():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"id": range(20000), "issue_d": rng.choice(pd.date_range("2013-01-01", periods=6, freq="MS"), 20000), "term": rng.choice([36, 60], 20000),
                      "target": rng.random(20000) < .16}).astype({"target": int})
    s = time_aware_sample(d, 5000, 42)
    assert abs(len(s) - 5000) < 20 and abs(s["target"].mean() - d["target"].mean()) < .003
    assert s["issue_d"].nunique() == 6 and s.equals(time_aware_sample(d, 5000, 42))


def test_text_parsers():
    assert parse_emp_length(pd.Series(["10+ years", "< 1 year", "3 years", "n/a", None])).fillna(-1).tolist() == [10, 0, 3, -1, -1]
    assert parse_number(pd.Series(["$12,000", "13.5%", " 36 months", "abc"])).fillna(-1).tolist() == [12000, 13.5, 36, -1]


def test_fico_representation_is_the_same_for_band_and_point():
    assert fico_band_midpoint([675, 677, 679]).tolist() == [677, 677, 677]
    assert fico_band_midpoint([850]).tolist() == [847] and fico_band_midpoint(fico_band_midpoint([712])) == fico_band_midpoint([712])


def test_engineered_features(customer):
    f = build_features(clean_inputs(pd.DataFrame([customer]))).iloc[0]
    assert f["loan_to_income"] == pytest.approx(20000 / 75000)
    assert f["principal_to_income"] == pytest.approx((20000 / 36) / (75000 / 12))


def test_preprocessing_learns_from_training_only(sample):
    X = build_features(clean_inputs(sample))
    prep = CreditPreprocessor().fit(X.iloc[:500])
    med, before = dict(prep.medians_), prep.transform(X.iloc[:5])
    shifted = X.iloc[500:].assign(annual_inc=1e7)
    prep.transform(shifted)
    assert prep.medians_ == med and np.array_equal(before, prep.transform(X.iloc[:5]))
    assert prep.medians_["annual_inc"] == X.iloc[:500]["annual_inc"].median()


def test_missing_values_and_unseen_categories_are_handled(predictor, customer):
    base = pd.DataFrame([customer])
    Z = predictor.encode(base.assign(emp_length=None, mort_acc=None, purpose="spaceship"))
    assert np.isfinite(Z).all()
    names = predictor.meta["encoded_features"]
    assert sum(Z[0, i] for i, n in enumerate(names) if n.startswith("purpose=")) == 0
    assert 0 < predictor.predict_pd(base.assign(emp_length=None, revol_util=None))[0] < 1


def test_synthetic_samples_are_labeled_and_reproducible():
    a, b = samples.generate(50, 3), samples.generate(50, 3)
    pd.testing.assert_frame_equal(a, b)
    assert a["customer_id"].str.startswith("SYN-").all() and not set(a) & schema.LEAKAGE_BLACKLIST


@pytest.mark.parametrize("n", [10, 100, 1000, 10000])
def test_shipped_samples(n):
    d = pd.read_csv(samples.ARTIFACTS.parent / "data" / "samples" / f"synthetic_{n}_customers.csv")
    assert len(d) == n and not set(d) & (schema.LEAKAGE_BLACKLIST | {"predicted_pd", "risk_category"})


@pytest.mark.skipif(not (samples.ARTIFACTS.parent / "data/samples/historical_holdout_1000.csv").exists(), reason="Private evaluation file excluded from distribution")
def test_shipped_holdout_has_no_labels_or_real_ids():
    d = pd.read_csv(samples.ARTIFACTS.parent / "data" / "samples" / "historical_holdout_1000.csv")
    assert not set(d) & (schema.LEAKAGE_BLACKLIST | {"id", "issue_d"}) and d["customer_id"].str.startswith("HIST-").all()


@pytest.mark.skipif(not cohort.COHORT_PATH.exists(), reason="needs the prepared historical cohort, which is not shipped")
def test_prepared_cohort_matches_manifest():
    d = cohort.load_cohort(["issue_d", "term", "target", "split", "id"])
    m = json.loads((ARTIFACTS / "metadata" / "dataset_manifest.json").read_text())
    assert len(d) == m["cohort_rows"] and d["id"].is_unique
    assert d.loc[d["split"] == "train", "issue_d"].max() < d.loc[d["split"] == "valid", "issue_d"].min()
    assert set(d.loc[d["split"] == "oot36", "term"]) == {36}


def test_sql_files_run_on_a_small_database(ingested, tmp_path, monkeypatch):
    from src.data import sql
    con, _ = ingested
    d = cohort.build_cohort(con)
    p = tmp_path / "cohort.parquet"
    d.to_parquet(p)
    monkeypatch.setattr(sql, "COHORT_PATH", p)
    monkeypatch.setattr(sql, "OUT", tmp_path / "out")
    r = sql.run_all(con)
    assert len(r) == 15 and r["01_portfolio_overview"]["loans"].sum() == 6
    assert set(r["07_default_rate_by_term"]["loans"]) == {2}


def test_csv_audit_and_duplicate_guard(ingested, tmp_path):
    info = ingested[1]
    assert info["unique_loan_ids"] == 6 and info["excluded_missing_status_or_issue_date"] == 1
    assert info["missing_by_column"]["loan_status"] == 1
    path = tmp_path / "repeat.csv.gz"
    raw_csv(path, [{}, {}])
    with pytest.raises(ValueError, match="duplicate"):
        ingest.ingest_kaggle(ingested[0], path)


def test_private_exports(tmp_path, sample):
    from scripts.build_artifacts import export_holdouts
    data = pd.concat([sample] * 10, ignore_index=True).assign(target=np.arange(10000) % 2, id=np.arange(10000))
    export_holdouts(data, "2019-03-01", "v1", tmp_path)
    for n in (10, 100, 1000, 10000):
        x = pd.read_csv(tmp_path / f"historical_holdout_{n}.csv")
        y = pd.read_csv(tmp_path / f"historical_holdout_{n}_outcomes.csv")
        assert set(x) == {"customer_id", "int_rate", *schema.MODEL_INPUTS}
        assert len(x) == n and x.customer_id.is_unique and x.customer_id.equals(y.customer_id)
        assert y.model_version.eq("v1").all()


def test_financial_assumptions_exclude_later_vintages(tmp_path):
    from src.finance.engine import estimate_from_repayments
    f = tmp_path / "repayments.csv.gz"
    raw_csv(f, [{"id": str(i), "term": f"{term} months", "issue_d": issue, "loan_status": status}
                for i, (term, issue, status) in enumerate(
                    (t, d, s) for t in (36, 60) for d in ("Jun-2013", "Jan-2014") for s in ("Fully Paid", "Charged Off"))])
    con = ingest.connect(":memory:")
    ingest.ingest_kaggle(con, f)
    result = estimate_from_repayments(con)
    for term in ("36", "60"):
        assert result["loans"][term] == {"repaid": 1, "charged_off": 1}
