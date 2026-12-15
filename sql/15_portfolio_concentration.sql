-- How concentrated lending is by purpose
-- Shows: Running total and share windows
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
with p as (select purpose, sum(loan_amnt) as volume from cohort group by purpose)
select purpose, round(volume / 1e6, 1) as volume_musd, round(100 * volume / sum(volume) over (), 2) as share_pct,
       round(100 * sum(volume) over (order by volume desc rows unbounded preceding) / sum(volume) over (), 2) as cumulative_share_pct
from p
order by volume desc;
