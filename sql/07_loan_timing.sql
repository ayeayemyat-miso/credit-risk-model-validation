-- 07_loan_timing.sql
-- When development loans (36 months, issued 2011-2013) stopped being paid.
-- Month 0 = the month of issue. Bad loans: month of the last payment before charge-off.
-- Repaid loans: month of the last payment. Later months are counted in month 36.
-- Used by src/ecl_illustration.py. 2014 and 2015 loans are left out on purpose.
CREATE OR REPLACE TABLE rpt_loan_timing AS
WITH last_month AS (
    SELECT least(greatest(coalesce(datediff('month', issue_month, last_payment_month), 0), 0), 36) AS month,
           is_bad
    FROM scorecard_sample JOIN loans USING (loan_id)
    WHERE sample = 'development'
)
SELECT grid.month::INTEGER                  AS month,
       count(*) FILTER (is_bad = 1)         AS bad_loans,
       count(*) FILTER (is_bad = 0)         AS repaid_loans
FROM generate_series(0, 36) AS grid(month) LEFT JOIN last_month USING (month)
GROUP BY grid.month
ORDER BY grid.month;
