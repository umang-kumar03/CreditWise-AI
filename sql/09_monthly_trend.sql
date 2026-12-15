-- Monthly lending volume and year-on-year growth, all loans
-- Shows: LAG over months
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
with monthly as (
    select date_trunc('month', issue_d)::date as month, count(*) as loans, sum(loan_amnt) / 1e6 as volume_musd
    from loans group by 1
)
select month, loans, round(volume_musd, 2) as volume_musd,
       round(100 * (volume_musd / lag(volume_musd, 12) over (order by month) - 1), 1) as yoy_growth_pct
from monthly
order by month;
