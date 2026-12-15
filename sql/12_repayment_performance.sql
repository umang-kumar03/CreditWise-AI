-- Cash actually received on resolved loans
-- Shows: JOIN of application data with repayment cash flows. Never used as model features
-- Run by src/data/sql.py against DuckDB. Tables: loans (all statuses), cohort (mature resolved loans), repayment.
select r.term as term_months, r.loan_status, count(*) as loans,
       round(100 * sum(r.total_rec_prncp) / sum(r.loan_amnt), 1) as principal_repaid_pct,
       round(100 * sum(r.recoveries - r.collection_recovery_fee) / sum(r.loan_amnt), 1) as net_recovery_pct,
       round(sum(r.total_rec_int) / sum(r.loan_amnt) * 100, 1) as interest_received_pct
from repayment r
join loans l on l.id = r.id
where l.issue_d between date '2010-01-01' and date '2014-02-28'
group by r.term, r.loan_status
order by r.term, r.loan_status;
