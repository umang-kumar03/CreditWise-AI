-- Charge-off rate by loan size quartile
-- Shows: NTILE window function
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
with sized as (select loan_amnt, target, ntile(4) over (order by loan_amnt, id) as size_quartile from cohort)
select size_quartile, min(loan_amnt) as min_usd, max(loan_amnt) as max_usd, count(*) as loans,
       round(100 * avg(target), 2) as default_rate_pct
from sized
group by size_quartile
order by size_quartile;
