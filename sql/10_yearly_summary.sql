-- Yearly volume, status mix and the cost of immature vintages
-- Shows: Conditional aggregation with FILTER
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select year(issue_d) as issue_year, count(*) as loans, round(sum(loan_amnt) / 1e6, 1) as volume_musd,
       round(100.0 * count(*) filter (where loan_status in ('Fully Paid', 'Charged Off')) / count(*), 1) as resolved_pct,
       round(100.0 * count(*) filter (where loan_status = 'Charged Off')
             / nullif(count(*) filter (where loan_status in ('Fully Paid', 'Charged Off')), 0), 2)
           as default_rate_among_resolved_pct
from loans
group by issue_year
order by issue_year;
