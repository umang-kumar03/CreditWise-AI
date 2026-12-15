-- Missing values in the modeling cohort
-- Shows: UNPIVOT-style UNION ALL
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
with total as (select count(*) as n from cohort)
select column_name, missing, round(100.0 * missing / n, 3) as missing_pct
from (
    select 'annual_inc' as column_name, count(*) filter (where annual_inc is null) as missing from cohort
    union all select 'dti', count(*) filter (where dti is null) from cohort
    union all select 'emp_length', count(*) filter (where emp_length is null or emp_length = 'n/a') from cohort
    union all select 'revol_util', count(*) filter (where revol_util is null) from cohort
    union all select 'inq_last_6mths', count(*) filter (where inq_last_6mths is null) from cohort
    union all select 'mort_acc', count(*) filter (where mort_acc is null) from cohort
    union all select 'credit_history_months', count(*) filter (where credit_history_months is null) from cohort
) m cross join total
order by missing desc;
