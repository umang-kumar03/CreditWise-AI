"""Get the Lending Club data: Kaggle (preferred) or verified public Git copies of the same loans."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from src.utils.config import DATA, load_config, sha256

RAW = DATA / "raw"
MIRRORS = RAW / "mirrors"

# Public Git repositories that store extracts of accepted_2007_to_2018Q4.csv, pinned to exact commits.
# They are data sources only: no code from them is executed or copied.
MIRROR_SOURCES = {
    "full_rows": {
        "repo": "https://github.com/Pc021/credit-risk-survival-analysis",
        "commit": "fd6c983be76eb890f11dbe08c550da91f80b06bb",
        "path": "data/bronze/tabela_bronze.parquet",
        "role": "Every row of the Kaggle file, 20 of its 151 columns, values unmodified",
    },
    "resolved_features": {
        "repo": "https://github.com/charanteja101/credit-scoring-system",
        "commit": "a297584bcc263989234b46a7b98136f6b0ad1849",
        "path": "data/processed/loans_2012_2016.csv.gz",
        "role": "Resolved 2012-2016 loans with the bureau columns missing from full_rows",
    },
    "full_columns_sample": {
        "repo": "https://github.com/Juan-Ferreyra/Lending-club-riesgo-crediticio",
        "commit": "28fbd2b8c980bd86c0a87010fe3fee50c4f36fce",
        "path": "data/lending_club_muestra.csv.gz",
        "role": "115,000 resolved loans with all 151 original columns. Used for repayment cash flows and as a check",
    },
    "cross_check": {
        "repo": "https://github.com/Sanaurrehmanarain/dynamic-credit-risk-xai",
        "commit": "0f626054bc867e2e2c5d003da021eafab20be857",
        "path": "data/processed/pd_cohort_2011_2015_36m.parquet",
        "role": "Independent 36-month extract with loan ids. Used only to verify the join",
    },
}

MANUAL = """Manual download
  1. Sign in at https://www.kaggle.com/datasets/wordsforthewise/lending-club
  2. Download accepted_2007_to_2018Q4.csv.gz (or the extracted .csv)
  3. Put it in data/raw/
  4. Run: python scripts/prepare_data.py --source kaggle"""


def find_kaggle_file() -> Path | None:
    """The compressed or uncompressed accepted-loans file anywhere under data/raw."""
    for pattern in ("accepted_2007_to_2018Q4.csv.gz", "accepted_2007_to_2018Q4.csv"):
        for p in sorted(RAW.rglob(pattern)):
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
    return None


def verify_kaggle_file(path: Path) -> dict:
    cfg = load_config()["dataset"]
    digest = sha256(path)
    return {"file": path.name, "size_bytes": path.stat().st_size, "sha256": digest,
            "matches_expected": digest == cfg["expected_sha256"] if path.suffix == ".gz" else None}


def download_kagglehub() -> Path:
    import kagglehub
    src = Path(kagglehub.dataset_download(load_config()["dataset"]["kaggle_id"]))
    hits = [p for p in src.rglob("accepted_2007_to_2018Q4.csv*") if p.is_file()]
    if not hits:
        raise FileNotFoundError("kagglehub finished but the accepted-loans file is not in the download")
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / hits[0].name
    if not dest.exists():
        shutil.copy2(hits[0], dest)
    return dest


def download_kaggle_cli() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    cfg = load_config()["dataset"]
    subprocess.run(["kaggle", "datasets", "download", "-d", cfg["kaggle_id"], "-p", str(RAW), "--unzip"], check=True)
    path = find_kaggle_file()
    if path is None:
        raise FileNotFoundError("The Kaggle CLI finished but the accepted-loans file was not found in data/raw")
    return path


def download_mirrors() -> dict[str, Path]:
    """Sparse-clone only the needed files at the pinned commits."""
    MIRRORS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    out = {}
    for name, m in MIRROR_SOURCES.items():
        d = MIRRORS / name
        run = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True, env=env, capture_output=True)  # noqa: B023
        if not (d / m["path"]).exists():
            d.mkdir(parents=True, exist_ok=True)
            if not (d / ".git").exists():
                run("init", "-q")
                run("remote", "add", "origin", m["repo"])
                run("config", "remote.origin.promisor", "true")
                run("config", "remote.origin.partialclonefilter", "blob:none")
            run("sparse-checkout", "set", "--no-cone", "/" + m["path"])
            run("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", m["commit"])
            run("checkout", "-q", "FETCH_HEAD")
        out[name] = d / m["path"]
        print(f"  {name}: ready")
    return out


def mirror_paths() -> dict[str, Path] | None:
    paths = {k: MIRRORS / k / m["path"] for k, m in MIRROR_SOURCES.items()}
    return paths if all(p.exists() for p in paths.values()) else None
