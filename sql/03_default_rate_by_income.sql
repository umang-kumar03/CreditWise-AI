-- Charge-off rate by income group
-- Shows: CASE WHEN buckets
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select case when annual_inc < 40000 then '1. Under 40k' when annual_inc < 60000 then '2. 40k-60k'
            when annual_inc < 80000 then '3. 60k-80k' when annual_inc < 120000 then '4. 80k-120k'
            else '5. 120k and over' end as income_group,
       count(*) as loans, round(100 * avg(target), 2) as default_rate_pct, round(avg(loan_amnt)) as avg_loan_usd
from cohort
group by income_group
order by income_group;
