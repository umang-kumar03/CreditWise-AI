"""Build the DuckDB database, the modeling cohort and the dataset manifest."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import acquire, cohort, ingest  # noqa: E402
from src.utils.config import ARTIFACTS, load_config, sha256  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["auto", "kaggle", "mirrors"], default="kaggle")
    ap.add_argument("--mode", choices=["quick", "standard", "full"], default="standard")
    a = ap.parse_args()
    kaggle, mirrors = acquire.find_kaggle_file(), acquire.mirror_paths()
    src = a.source if a.source != "auto" else ("kaggle" if kaggle else "mirrors")
    if (src == "kaggle" and not kaggle) or (src == "mirrors" and not mirrors):
        print("Data not found. Run scripts/download_data.py first.\n" + acquire.MANUAL)
        return 1
    if src == "kaggle":
        verified = acquire.verify_kaggle_file(kaggle)
        if verified["matches_expected"] is False:
            raise ValueError("Compressed Kaggle file checksum mismatch. Verify the dataset version before preparing data.")
    con = ingest.connect()
    if src == "kaggle":
        info = ingest.ingest_kaggle(con, kaggle) | {"file": verified}
    else:
        info = ingest.ingest_mirrors(con, mirrors)
        info["files"] = {k: {**acquire.MIRROR_SOURCES[k],
                             "sha256": {f.name: sha256(f) for f in (sorted(p.glob("*.parquet")) if p.is_dir() else [p])}}
                         for k, p in mirrors.items()}
    q = lambda s: ingest.rows(con, s)  # noqa: E731
    df = cohort.build_cohort(con, a.mode)
    cohort.COHORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cohort.COHORT_PATH, index=False)
    splits = cohort.split_summary(df)
    cfg = load_config()["dataset"]
    lo, hi, last = q("select min(issue_d), max(issue_d), max(last_pymnt_d) from loans")[0]
    manifest = {
        "dataset": cfg["name"], "kaggle_id": cfg["kaggle_id"], "required_file": cfg["file"],
        "kaggle_file_sha256_published": cfg["expected_sha256"],
        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": a.mode,
        "ingestion": info, "loans": q("select count(*) from loans")[0][0],
        "issue_range": [str(lo), str(hi)], "last_payment_observed": str(last),
        "status_counts": dict(q("select loan_status, count(*) from loans group by 1 order by 2 desc")),
        "repayment_rows": q("select count(*) from repayment")[0][0],
        "cohort_rows": len(df), "cohort_fingerprint_sha256": sha256(cohort.COHORT_PATH),
        "splits": json.loads(splits.to_json(orient="records", date_format="iso")),
    }
    out = ARTIFACTS / "metadata" / "dataset_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(splits.to_string(index=False))
    print(json.dumps({k: v for k, v in info.items() if k != "files"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
