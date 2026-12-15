-- Average interest rate by Lending Club grade, with the realised charge-off rate
-- Shows: Why grade and rate are excluded: they already encode the lender's risk view
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select grade, count(*) as loans, round(avg(int_rate), 2) as avg_interest_rate_pct,
       round(min(int_rate), 2) as min_rate_pct, round(max(int_rate), 2) as max_rate_pct,
       round(100.0 * avg((loan_status = 'Charged Off')::int), 2) as default_rate_pct
from loans
where loan_status in ('Fully Paid', 'Charged Off')
group by grade
order by grade;
