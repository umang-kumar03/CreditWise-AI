"""Create every saved artifact the app shows: SQL results, EDA, SHAP, fairness, comparison, drift reference, samples."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import generate_samples  # noqa: E402
from src.data import eda, ingest, samples, sql  # noqa: E402
from src.data.cohort import load_cohort  # noqa: E402
from src.evaluation import comparison, fairness, plots  # noqa: E402
from src.explainability.shap_engine import explain  # noqa: E402
from src.features.engineering import clean_inputs  # noqa: E402
from src.features.schema import FIELDS, MODEL_INPUTS  # noqa: E402
from src.finance.engine import default_assumptions  # noqa: E402
from src.inference.assessment import assess  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402
from src.monitoring import drift  # noqa: E402
from src.optimization.portfolio import Constraints, compare_strategies, optimize  # noqa: E402
from src.policies.engine import compare_policies, preset_policies  # noqa: E402
from src.portfolio.stress import run_stress  # noqa: E402
from src.reporting import powerbi  # noqa: E402
from src.utils.config import ARTIFACTS, DATA, ROOT, sha256  # noqa: E402


def dump(name, obj):
    (ARTIFACTS / name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def rate_ablation(cohort) -> dict:
    """What the lender's interest rate would add. Evidence for leaving it out, not a candidate model."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    from src.data.cohort import xy
    from src.models.zoo import make_model
    from src.preprocessing.pipeline import CreditPreprocessor
    params = json.loads((ARTIFACTS / "metrics" / "tuning.json").read_text())["LightGBM"]["best_params"]
    (Xtr, ytr), (Xte, yte) = xy(cohort, "train"), xy(cohort, "test")
    prep = CreditPreprocessor().fit(Xtr)
    Z, names, out = {"train": prep.transform(Xtr), "test": prep.transform(Xte)}, list(prep.feature_names_), {"model": "LightGBM", "params": params}
    rate = {s: cohort.loc[cohort["split"] == s, "int_rate"].to_numpy()[:, None] for s in Z}
    for key, extra in (("without_rate", False), ("with_rate", True)):
        A = {s: np.hstack([z, rate[s]]) if extra else z for s, z in Z.items()}
        p = make_model("lightgbm", names + ["int_rate"] * extra, **params).fit(A["train"], ytr).predict_proba(A["test"])[:, 1]
        out[key] = {"roc_auc": roc_auc_score(yte, p), "pr_auc": average_precision_score(yte, p)}
    return out


def export_holdouts(test, snapshot, version, directory):
    """Private inference files and separate as-of outcome tables. Never distribute these rows."""
    for size in (10, 100, 1000, 10000):
        if size > len(test):
            continue
        h = test.sample(size, random_state=5).reset_index(drop=True)
        h["customer_id"] = [f"HIST-{size}-{i + 1:05d}" for i in range(size)]
        name = f"historical_holdout_{size}"
        h[["customer_id", *MODEL_INPUTS, "int_rate"]].to_csv(directory / f"{name}.csv", index=False)
        pd.DataFrame({"customer_id": h.customer_id, "actual_outcome": h.target.map({0: "Fully Paid", 1: "Charged Off"}),
                      "outcome_date": snapshot, "evaluation_horizon_months": h.term,
                      "model_version": version}).to_csv(directory / f"{name}_outcomes.csv", index=False)


def main():
    cohort, pred, a = load_cohort(), Predictor.load(), default_assumptions()
    con = ingest.connect(read_only=True)
    sql.run_all(con)
    con.close()
    eda.run(cohort)
    train = cohort[cohort["split"] == "train"]
    clean = clean_inputs(train[MODEL_INPUTS])
    clean["fico_score"] = train["fico_score"]
    dump("metadata/drift_reference.json", drift.build_reference(clean, pred.predict_pd(train)))
    dump("metadata/synthetic_generator.json", samples.fit_statistics(clean.assign(int_rate=train["int_rate"])))
    generate_samples.main()

    scored = {s: pd.read_parquet(DATA / "processed" / f"scored_{s}.parquet").rename(columns={"pd": "predicted_pd"}) for s in ("test", "valid")}
    scored = {s: d.assign(**{c: v for c, v in clean_inputs(d[MODEL_INPUTS]).items()}) for s, d in scored.items()}
    sample = scored["valid"].sample(min(4000, len(scored["valid"])), random_state=0)
    sv, _ = explain(pred, sample[MODEL_INPUTS])
    feats = pred.features(sample[MODEL_INPUTS])
    imp = sv.abs().mean().sort_values(ascending=False)
    show = sv.sample(500, random_state=1).index
    dump("metrics/shap_global.json", {
        "rows": len(sample), "window": "validation, July to September 2013", "importance": imp.to_dict(),
        "beeswarm": {f: {"shap": sv.loc[show, f].round(4).tolist(),
                         "rank": (feats[f].rank(pct=True) if feats[f].dtype != object else pd.Series(np.nan, index=feats.index)).loc[show].round(3).fillna(-1).tolist()}
                     for f in imp.index[:12]}})

    dump("metrics/ablation_interest_rate.json", rate_ablation(cohort))
    pol = preset_policies(pred.meta["thresholds"])
    fairness.subgroup_report(scored["test"], pol["Balanced"].max_pd).round(5).to_csv(ARTIFACTS / "metrics" / "fairness.csv", index=False)
    dump("metrics/lending_comparison.json", comparison.compare(scored["test"], a, pol["Balanced"]))

    last = json.loads((ARTIFACTS / "metadata" / "dataset_manifest.json").read_text())["last_payment_observed"]
    export_holdouts(scored["test"], last, pred.version, DATA / "samples")

    # Power BI tables from the labelled synthetic 1,000-customer batch
    batch, _ = assess(pred, pd.read_csv(DATA / "samples" / "synthetic_1000_customers.csv"), a, pol["Balanced"])
    c = Constraints(budget=float(round(0.4 * batch["loan_amnt"].sum(), -4)), max_portfolio_pd=0.12, max_purpose_share=0.6)
    opt = optimize(batch, c)
    tables = powerbi.build_tables(batch, compare_policies(batch, pol.values()), compare_strategies(batch, c, optimized=opt), run_stress(batch, a), opt["chosen"])
    (ROOT / "powerbi" / "data").mkdir(parents=True, exist_ok=True)
    for n, t in tables.items():
        t.to_csv(ROOT / "powerbi" / "data" / f"{n}.csv", index=False)
    plots.run()
    dump("metadata/data_dictionary.json", {n: {"label": f.label, "unit": f.unit, "type": f.kind, "required": f.critical, "description": f.description}
                                           for n, f in FIELDS.items()})
    manifest = {p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in sorted(ARTIFACTS.rglob("*")) if p.is_file() and p.name not in ("artifact_manifest.json", "experiments.db", ".gitkeep")}
    dump("metadata/artifact_manifest.json", manifest)
    print(f"{len(manifest)} artifacts, {sum(m['bytes'] for m in manifest.values()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
