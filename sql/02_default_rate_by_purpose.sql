-- Charge-off rate by loan purpose
-- Shows: GROUP BY, HAVING and RANK
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select purpose, count(*) as loans, round(100 * avg(target), 2) as default_rate_pct,
       rank() over (order by avg(target) desc) as risk_rank
from cohort
group by purpose
having count(*) >= 500          -- drop purposes too small to read
order by risk_rank;
