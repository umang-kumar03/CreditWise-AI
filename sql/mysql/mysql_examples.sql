-- MySQL 8 versions of selected queries. These are examples: they were not run against a MySQL server.
-- Differences from DuckDB: no FILTER clause, booleans are 0/1, and dates use DATE_FORMAT.

-- Charge-off rate by purpose
SELECT purpose, COUNT(*) AS loans, ROUND(100 * AVG(target), 2) AS default_rate_pct,
       RANK() OVER (ORDER BY AVG(target) DESC) AS risk_rank
FROM cohort
GROUP BY purpose
HAVING COUNT(*) >= 500
ORDER BY risk_rank;

-- Resolved share and charge-off rate by year
SELECT YEAR(issue_d) AS issue_year, COUNT(*) AS loans,
       ROUND(100 * AVG(loan_status IN ('Fully Paid', 'Charged Off')), 1) AS resolved_pct,
       ROUND(100 * SUM(loan_status = 'Charged Off')
             / NULLIF(SUM(loan_status IN ('Fully Paid', 'Charged Off')), 0), 2) AS default_rate_pct
FROM loans
GROUP BY YEAR(issue_d)
ORDER BY issue_year;

-- Monthly volume with the previous month
WITH monthly AS (
    SELECT DATE_FORMAT(issue_d, '%Y-%m-01') AS month, SUM(loan_amnt) / 1e6 AS volume_musd
    FROM loans GROUP BY DATE_FORMAT(issue_d, '%Y-%m-01')
)
SELECT month, volume_musd, LAG(volume_musd) OVER (ORDER BY month) AS previous_month
FROM monthly
ORDER BY month;

-- Loan size quartiles
WITH sized AS (SELECT loan_amnt, target, NTILE(4) OVER (ORDER BY loan_amnt, id) AS size_quartile FROM cohort)
SELECT size_quartile, MIN(loan_amnt) AS min_usd, MAX(loan_amnt) AS max_usd, ROUND(100 * AVG(target), 2) AS default_rate_pct
FROM sized
GROUP BY size_quartile;
