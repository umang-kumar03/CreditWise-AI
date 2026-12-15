-- Segments with a charge-off rate at least 1.5 times the average
-- Shows: HAVING against a subquery
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select purpose, term as term_months, case when fico_score < 700 then 'FICO under 700' else 'FICO 700 and over' end as fico_group,
       count(*) as loans, round(100 * avg(target), 2) as default_rate_pct,
       round(avg(target) / (select avg(target) from cohort), 2) as times_average
from cohort
group by purpose, term, fico_group
having count(*) >= 300 and avg(target) >= 1.5 * (select avg(target) from cohort)
order by default_rate_pct desc
limit 15;
