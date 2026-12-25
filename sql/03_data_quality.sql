-- 03_data_quality.sql
-- One row per check. "fail_rows" must be 0 for BLOCKER checks.
-- INFO checks only count things a reader should know about.

CREATE OR REPLACE TABLE rpt_data_quality AS
SELECT 1 AS check_no, 'BLOCKER' AS severity, 'duplicate loan ids' AS check_name,
       count(*) - count(DISTINCT loan_id) AS fail_rows FROM loans
UNION ALL SELECT 2, 'BLOCKER', 'raw rows neither loaded nor rejected',
       (SELECT count(*) FROM raw_loans) - (SELECT count(*) FROM loans)
       - (SELECT count(*) FROM rejected_rows)
UNION ALL SELECT 3, 'BLOCKER', 'missing issue month', count(*) FROM loans WHERE issue_month IS NULL
UNION ALL SELECT 4, 'BLOCKER', 'term is not 36 or 60 months', count(*) FROM loans
       WHERE term_months IS NULL OR term_months NOT IN (36, 60)
UNION ALL SELECT 5, 'BLOCKER', 'loan status not mapped to an outcome', count(*) FROM loans WHERE outcome IS NULL
UNION ALL SELECT 6, 'BLOCKER', 'loan amount missing or not positive', count(*) FROM loans
       WHERE funded_amnt IS NULL OR funded_amnt <= 0
UNION ALL SELECT 7, 'INFO', 'annual income missing or zero', count(*) FROM loans
       WHERE annual_inc IS NULL OR annual_inc = 0
UNION ALL SELECT 8, 'INFO', 'dti missing or placeholder (-1, 999)', count(*) FROM loans WHERE dti IS NULL
UNION ALL SELECT 9, 'INFO', 'revolving utilisation above 100%', count(*) FROM loans WHERE revol_util > 100
UNION ALL SELECT 10, 'INFO', 'employment length missing', count(*) FROM loans WHERE emp_length_years IS NULL
UNION ALL SELECT 11, 'INFO', 'bad loans with no payment date', count(*) FROM loans
       WHERE outcome = 'BAD' AND last_payment_month IS NULL
UNION ALL SELECT 12, 'INFO', 'loans outside the credit policy', count(*) FROM loans WHERE is_policy_exception
UNION ALL SELECT 13, 'INFO', 'joint applications', count(*) FROM loans WHERE application_type = 'Joint App'
ORDER BY check_no;

-- Share of missing values by quarter. Some credit bureau fields start late, so
-- "missing" there means "old loan", not "risky borrower":
--   from about April 2012:  mort_acc, bc_util, acc_open_past_24mths,
--                           percent_bc_gt_75, mths_since_recent_inq
--   from about August 2012: tot_cur_bal, avg_cur_bal, tot_hi_cred_lim,
--                           mo_sin_old_rev_tl_op
-- Check this before using a field in the scorecard.
CREATE OR REPLACE TABLE rpt_missing_by_quarter AS
WITH shares AS (
    SELECT
        date_trunc('quarter', issue_month)::DATE AS issue_quarter,
        count(*)                                 AS loans,
        avg((COLUMNS('^(emp_length_years|annual_inc_combined|dti_combined|open_acc|pub_rec_bankruptcies|revol_util|bc_util|mort_acc|acc_open_past_24mths|avg_cur_bal|tot_cur_bal|tot_hi_cred_lim|percent_bc_gt_75|mo_sin_old_rev_tl_op|mths_since_recent_inq|mths_since_last_delinq|mths_since_last_record)$') IS NULL)::INTEGER) AS "\0"
    FROM loan_application
    WHERE term_months = 36 AND application_type = 'Individual'
    GROUP BY issue_quarter
)
UNPIVOT shares ON COLUMNS(* EXCLUDE (issue_quarter, loans))
INTO NAME field VALUE missing_share
ORDER BY field, issue_quarter;
