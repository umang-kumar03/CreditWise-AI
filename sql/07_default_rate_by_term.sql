-- Charge-off rate by loan duration, both terms over the same months
-- Shows: Like-for-like window, conditional aggregation
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select term as term_months, count(*) as loans, round(100 * avg(target), 2) as default_rate_pct,
       round(avg(int_rate), 2) as avg_interest_rate_pct, round(avg(loan_amnt)) as avg_loan_usd
from cohort
where issue_d <= date '2014-02-28'       -- the window in which both terms are fully mature
group by term
order by term;
