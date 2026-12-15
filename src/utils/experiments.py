"""Small SQLite experiment log."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from src.utils.config import ARTIFACTS

DB = ARTIFACTS / "metadata" / "experiments.db"
COLUMNS = ["experiment_id", "model_name", "variant", "dataset_version", "dataset_fingerprint", "training_date",
           "train_records", "valid_records", "calib_records", "test_records", "features", "hyperparameters",
           "metrics", "training_time_s", "random_seed", "artifact_location", "preprocessing_version",
           "calibration_method", "thresholds", "selected"]


def log_experiment(record: dict, db: Path = DB) -> None:
    missing = set(COLUMNS) - set(record)
    if missing:
        raise ValueError(f"Experiment record is missing {sorted(missing)}")
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    with con:
        con.execute(f"create table if not exists experiments ({', '.join(COLUMNS)}, primary key (experiment_id))")
        con.execute(f"insert or replace into experiments values ({','.join('?' * len(COLUMNS))})",
                    [json.dumps(record[c]) if isinstance(record[c], (dict, list)) else record[c] for c in COLUMNS])
    con.close()


def load_experiments(db: Path = DB) -> pd.DataFrame:
    if not Path(db).exists():
        return pd.DataFrame(columns=COLUMNS)
    con = sqlite3.connect(db)
    try:
        return pd.read_sql("select * from experiments order by training_date desc, experiment_id", con)
    finally:
        con.close()
