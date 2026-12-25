-- 01_load_raw.sql
-- Load the columns we need from the raw LendingClub CSV, all as text.
-- Nothing is cleaned here, so the table can always be compared with the file.
-- The Python runner sets the variable raw_path.
-- Post-origination FICO columns (last_fico_range_*) are deliberately not loaded:
-- they are known only after the loan was granted.

CREATE OR REPLACE TABLE raw_loans AS
SELECT
    id, issue_d, loan_status, term, application_type, policy_code,
    -- application-time data
    loan_amnt, funded_amnt, purpose, home_ownership, emp_length,
    annual_inc, annual_inc_joint, verification_status, dti, dti_joint, addr_state,
    fico_range_low, fico_range_high, earliest_cr_line,
    delinq_2yrs, inq_last_6mths, mths_since_last_delinq, mths_since_last_record,
    open_acc, total_acc, pub_rec, pub_rec_bankruptcies,
    revol_bal, revol_util, bc_util, mort_acc, acc_open_past_24mths,
    avg_cur_bal, tot_cur_bal, tot_hi_cred_lim, percent_bc_gt_75,
    mo_sin_old_rev_tl_op, mths_since_recent_inq,
    -- LendingClub's own risk view
    int_rate, installment, grade, sub_grade,
    -- what happened after the loan was granted
    last_pymnt_d, out_prncp, total_pymnt, total_rec_prncp, total_rec_int,
    recoveries, collection_recovery_fee
FROM read_csv(
    getvariable('raw_path'),
    header = true, all_varchar = true, delim = ',', quote = '"', escape = '"'
);
