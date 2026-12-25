-- 06_portfolio_summary.sql
-- Portfolio position at the snapshot, for monitoring dashboards.

CREATE OR REPLACE TABLE rpt_portfolio_by_status AS
SELECT
    outcome,
    loan_status,
    count(*)                             AS loans,
    count(*) / sum(count(*)) OVER ()     AS share_of_loans,
    sum(funded_amnt)                     AS funded_amount,
    sum(outstanding_principal)           AS outstanding_principal
FROM loans
GROUP BY outcome, loan_status
ORDER BY loans DESC;

-- "ever" columns cover every loan granted; "outstanding" columns cover only
-- money still owed at the snapshot.
CREATE OR REPLACE TABLE rpt_portfolio_by_grade AS
SELECT
    grade,
    count(*)                             AS loans_ever,
    sum(funded_amnt)                     AS funded_amount_ever,
    sum(outstanding_principal)           AS outstanding_principal,
    sum(outstanding_principal * int_rate) / sum(outstanding_principal)
                                         AS outstanding_weighted_interest_rate,
    sum(outstanding_principal) FILTER (loan_status = 'In Grace Period')
        / sum(outstanding_principal)     AS grace_period_share_of_outstanding,
    sum(outstanding_principal) FILTER (loan_status LIKE 'Late%' OR loan_status = 'Default')
        / sum(outstanding_principal)     AS late_or_default_share_of_outstanding
FROM loans
GROUP BY grade
ORDER BY grade;
