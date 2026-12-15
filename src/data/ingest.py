"""Standardize either source into one DuckDB database with the same tables.

loans      one row per accepted loan, every status. Application fields plus loan_status.
repayment  post-origination cash flows. Used for financial assumptions only, never for features.
"""
from __future__ import annotations

from pathlib import Path

import duckdb

from src.utils.config import DATA, load_config

DB_PATH = DATA / "interim" / "lending_club.duckdb"

LOANS_SELECT = """
    try_cast(id as bigint) as id,
    strptime(issue_d, '%b-%Y')::date as issue_d,
    loan_status,
    try_cast(loan_amnt as double) as loan_amnt,
    try_cast(regexp_extract(term, '(\\d+)', 1) as integer) as term,
    try_cast(replace(int_rate, '%', '') as double) as int_rate,
    try_cast(installment as double) as installment,
    grade, emp_length, home_ownership,
    try_cast(annual_inc as double) as annual_inc,
    try_cast(dti as double) as dti,
    try_strptime(earliest_cr_line, '%b-%Y')::date as earliest_cr_line,
    try_cast(fico_range_low as double) as fico_range_low,
    try_cast(open_acc as double) as open_acc,
    try_cast(pub_rec as double) as pub_rec,
    try_cast(replace(revol_util, '%', '') as double) as revol_util,
    try_strptime(last_pymnt_d, '%b-%Y')::date as last_pymnt_d
"""
BUREAU = ["purpose", "delinq_2yrs", "inq_last_6mths", "revol_bal", "total_acc", "mort_acc", "pub_rec_bankruptcies"]
BUREAU_SELECT = "purpose, " + ", ".join(f"try_cast({c} as double) as {c}" for c in BUREAU[1:])
REPAYMENT_SELECT = """
    try_cast(id as bigint) as id, strptime(issue_d, '%b-%Y')::date as issue_d, loan_status,
    try_cast(loan_amnt as double) as loan_amnt, try_cast(regexp_extract(term, '(\\d+)', 1) as integer) as term,
    try_cast(replace(int_rate, '%', '') as double) as int_rate, try_cast(installment as double) as installment,
    try_cast(total_rec_prncp as double) as total_rec_prncp, try_cast(total_rec_int as double) as total_rec_int,
    try_cast(recoveries as double) as recoveries,
    try_cast(collection_recovery_fee as double) as collection_recovery_fee
"""


def connect(path: Path | str = DB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    con.execute(f"set memory_limit='{load_config()['resources']['duckdb_memory']}'")
    return con


def rows(con, sql: str) -> list[tuple]:
    return con.execute(sql).fetchall()


def ingest_kaggle(con, csv_path: Path) -> dict:
    """Read the original 151-column CSV (compressed or not). Footer lines have no loan_status and are dropped."""
    path = str(csv_path).replace("'", "''")
    src = f"read_csv('{path}', all_varchar=true, header=true, null_padding=true, delim=',')"
    columns = [r[0] for r in rows(con, f"describe select * from {src}")]
    n_cols = len(columns)
    counts = rows(con, f"select count(*), count(columns(*)) from {src}")[0]
    n_rows = counts[0]
    missing = {name: n_rows - populated for name, populated in zip(columns, counts[1:])}
    con.execute(f"create or replace table loans as select {LOANS_SELECT}, {BUREAU_SELECT} from {src} "
                "where loan_status is not null and issue_d is not null")
    con.execute(f"create or replace table repayment as select {REPAYMENT_SELECT} from {src} "
                "where loan_status in ('Fully Paid','Charged Off') and issue_d is not null")
    loans, unique_ids = rows(con, "select count(*), count(distinct id) from loans")[0]
    if loans != unique_ids:
        raise ValueError("Missing or duplicate accepted loan IDs")
    return {"source": "kaggle_file", "raw_rows": n_rows, "raw_columns": n_cols,
            "missing_by_column": missing, "excluded_missing_status_or_issue_date": n_rows - loans,
            "unique_loan_ids": unique_ids}


def ingest_mirrors(con, paths: dict[str, Path]) -> dict:
    """Rebuild the same tables from public extracts and verify them against each other.

    `resolved_features` carries no loan id, so it is joined to the full-row extract on twelve exact
    attributes. Rows that do not match one-to-one are left without bureau fields and are not modelled.
    """
    full = f"read_parquet('{paths['full_rows']}/*.parquet')"
    con.execute(f"create or replace temp table base as select {LOANS_SELECT} from {full} where loan_status is not null")
    raw_rows = rows(con, f"select count(*) from {full}")[0][0]
    con.execute(f"""create or replace temp table feat as
        select row_number() over () as rn, * from read_csv('{paths['resolved_features']}')""")
    con.execute(f"""create or replace temp table matched as
        select b.id, f.rn, {', '.join('f.' + c for c in BUREAU)}
        from base b join feat f on b.issue_d = f.issue_d::date and b.term = f.term_months
         and b.loan_amnt = f.loan_amnt and b.annual_inc = f.annual_inc and b.open_acc = f.open_acc
         and b.pub_rec = f.pub_rec and b.fico_range_low + 2 = f.fico_avg
         and b.dti is not distinct from f.dti and b.revol_util is not distinct from f.revol_util
         and b.home_ownership is not distinct from f.home_ownership
         and (b.loan_status <> 'Fully Paid')::int = f."default"
        qualify count(*) over (partition by b.id) = 1 and count(*) over (partition by f.rn) = 1""")
    con.execute(f"""create or replace table loans as
        select b.*, {', '.join('m.' + c for c in BUREAU)} from base b left join matched m using (id)""")
    sample = f"read_csv('{paths['full_columns_sample']}', all_varchar=true)"
    con.execute(f"create or replace table repayment as select {REPAYMENT_SELECT} from {sample} "
                "where loan_status in ('Fully Paid','Charged Off')")

    def agreement(src: str) -> dict:
        cols = ["loan_status", "purpose", "delinq_2yrs", "revol_bal", "total_acc", "inq_last_6mths"]
        sel = ", ".join(f"avg((l.{c} is not distinct from {'s.' + c if c in ('loan_status', 'purpose') else f'try_cast(s.{c} as double)'})::int)"
                        for c in cols)
        r = rows(con, f"select count(*), {sel} from loans l join {src} s on l.id = try_cast(s.id as bigint) "
                      "where l.purpose is not null")[0]
        return {"loans_compared": r[0], **{c: round(v, 6) for c, v in zip(cols, r[1:])}}

    return {
        "source": "public_git_extracts", "raw_rows": raw_rows, "raw_columns": 20,
        "original_file_columns": 151,
        "matched_resolved_loans": rows(con, "select count(*) from matched")[0][0],
        "resolved_loans_2012_2016": rows(con, "select count(*) from base where loan_status in "
                                              "('Fully Paid','Charged Off') and year(issue_d) between 2012 and 2016")[0][0],
        "agreement_with_151_column_sample": agreement(sample),
        "agreement_with_independent_36m_extract": agreement(f"read_parquet('{paths['cross_check']}')"),
    }
