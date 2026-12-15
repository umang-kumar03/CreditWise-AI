-- Loan count, charge-off rate and volume by final status
-- Shows: Aggregation with a subquery for the share of the total
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select loan_status, count(*) as loans,
       round(100.0 * count(*) / (select count(*) from loans), 2) as pct_of_loans,
       round(sum(loan_amnt) / 1e6, 1) as volume_musd, round(avg(int_rate), 2) as avg_interest_rate_pct
from loans
group by loan_status
order by loans desc;
