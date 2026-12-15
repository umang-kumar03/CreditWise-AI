-- Charge-off rate by employment length
-- Shows: Handling of missing employment as its own group
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select coalesce(nullif(emp_length, 'n/a'), 'Not reported') as employment_length, count(*) as loans,
       round(100 * avg(target), 2) as default_rate_pct, round(median(annual_inc)) as median_income_usd
from cohort
group by employment_length
order by try_cast(regexp_extract(employment_length, '(\d+)', 1) as int) nulls last, employment_length desc;
