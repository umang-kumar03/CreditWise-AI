-- Charge-off rate by origination quarter and term
-- Shows: Vintages, moving average window
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
with vintage as (
    select date_trunc('quarter', issue_d)::date as quarter, term, count(*) as loans, 100 * avg(target) as default_rate
    from cohort group by 1, 2
)
select quarter, term as term_months, loans, round(default_rate, 2) as default_rate_pct,
       round(avg(default_rate) over (partition by term order by quarter rows between 3 preceding and current row), 2)
           as moving_avg_4q_pct
from vintage
order by term_months, quarter;
