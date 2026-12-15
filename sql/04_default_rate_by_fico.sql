-- Charge-off rate by credit score band
-- Shows: CTE, CASE WHEN and LAG to show the step between bands
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
with banded as (
    select case when fico_score < 680 then '660-679' when fico_score < 700 then '680-699'
                when fico_score < 720 then '700-719' when fico_score < 740 then '720-739'
                when fico_score < 780 then '740-779' else '780 and over' end as fico_band, target
    from cohort
), by_band as (
    select fico_band, count(*) as loans, 100 * avg(target) as default_rate from banded group by fico_band
)
select fico_band, loans, round(default_rate, 2) as default_rate_pct,
       round(default_rate - lag(default_rate) over (order by fico_band), 2) as change_from_lower_band_pts
from by_band
order by fico_band;
