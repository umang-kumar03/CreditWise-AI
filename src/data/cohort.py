"""Define the modeling cohort, the target and the chronological split."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.schema import MODEL_INPUTS
from src.utils.config import DATA, load_config

COHORT_PATH = DATA / "processed" / "cohort.parquet"
SPLITS = ["train", "valid", "calib", "test", "oot36"]

COHORT_SQL = """
select id, issue_d, int_rate, installment,
       (loan_status = 'Charged Off')::int as target,
       annual_inc, loan_amnt, term, fico_range_low + 2 as fico_score, dti, delinq_2yrs, emp_length,
       (year(issue_d) - year(earliest_cr_line)) * 12 + month(issue_d) - month(earliest_cr_line)
           as credit_history_months,
       home_ownership, purpose, revol_bal, revol_util, open_acc, total_acc, inq_last_6mths, mort_acc, pub_rec
from loans
where loan_status in ('Fully Paid', 'Charged Off')      -- terminal outcomes only
  and purpose is not null                               -- full feature set available
  and annual_inc > 0 and loan_amnt > 0
  and issue_d >= '{start}'
  and (issue_d <= '{test_end}' or (term = 36 and issue_d <= '{oot_end}'))   -- mature vintages only
order by issue_d, id
"""


def assign_split(issue_d: pd.Series, cfg: dict | None = None) -> pd.Series:
    """Chronological windows. Each loan falls in exactly one."""
    c = cfg or load_config()["cohort"]
    d = pd.to_datetime(issue_d)
    edges = [pd.Timestamp(c[k]) for k in ("train_end", "valid_end", "calib_end", "test_end")]
    return pd.Series(np.array(SPLITS)[np.searchsorted(np.array(edges, dtype="datetime64[ns]"),
                                                      d.to_numpy(dtype="datetime64[ns]"), side="left")],
                     index=issue_d.index)


def time_aware_sample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Sample the same fraction from every month x term x outcome cell, so vintages and default rates survive."""
    if n is None or len(df) <= n:
        return df
    month = pd.to_datetime(df["issue_d"]).dt.to_period("M").astype(str)
    keys = [month, df["term"], df["target"]]
    return df.groupby(keys, group_keys=False).sample(frac=n / len(df), random_state=seed).sort_values(["issue_d", "id"])


def build_cohort(con, mode: str = "standard") -> pd.DataFrame:
    """`mode` limits the development window (train to test). The later 36-month window is evaluation only."""
    cfg = load_config()
    df = con.execute(COHORT_SQL.format(**cfg["cohort"])).df()
    df["split"] = assign_split(df["issue_d"])
    dev, oot = df[df["split"] != "oot36"], df[df["split"] == "oot36"]
    limit = cfg["modes"][mode]
    frac = 1.0 if limit is None else min(1.0, limit / len(dev))
    dev = time_aware_sample(dev, limit, cfg["seed"])
    oot = time_aware_sample(oot, None if frac == 1 else int(len(oot) * frac), cfg["seed"])
    return pd.concat([dev, oot]).reset_index(drop=True)


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("split", sort=False)
    out = g.agg(first_issue=("issue_d", "min"), last_issue=("issue_d", "max"), loans=("target", "size"),
                defaults=("target", "sum"), default_rate=("target", "mean"),
                share_60m=("term", lambda s: float((s == 60).mean())))
    return out.reindex([s for s in SPLITS if s in out.index]).reset_index()


def load_cohort(columns=None) -> pd.DataFrame:
    if not COHORT_PATH.exists():
        raise FileNotFoundError("data/processed/cohort.parquet is missing. Run scripts/download_data.py and "
                                "scripts/prepare_data.py first.")
    return pd.read_parquet(COHORT_PATH, columns=columns)


def xy(df: pd.DataFrame, split: str):
    from src.features.engineering import build_features, clean_inputs
    part = df[df["split"] == split]
    return build_features(clean_inputs(part[MODEL_INPUTS])), part["target"].to_numpy()
