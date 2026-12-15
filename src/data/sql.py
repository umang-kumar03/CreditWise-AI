"""Run the SQL files in sql/ with DuckDB and save the results the app and notebooks display."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.cohort import COHORT_PATH
from src.utils.config import ARTIFACTS, ROOT

SQL_DIR = ROOT / "sql"
OUT = ARTIFACTS / "eda" / "sql"


def sql_files() -> list[Path]:
    return sorted(SQL_DIR.glob("*.sql"))


def title(path: Path) -> str:
    return path.read_text(encoding="utf-8").splitlines()[0].lstrip("- ").strip()


def run_all(con) -> dict[str, pd.DataFrame]:
    con.execute(f"create or replace temp view cohort as select * from read_parquet('{COHORT_PATH.as_posix()}')")
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in sql_files():
        out[f.stem] = con.execute(f.read_text(encoding="utf-8")).df()
        out[f.stem].to_csv(OUT / f"{f.stem}.csv", index=False)
    return out
