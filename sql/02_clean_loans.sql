-- 02_clean_loans.sql
-- Turn the raw text into typed, documented loan records.

-- Rows that are not loans: "Total amount funded ..." notes and one section heading.
CREATE OR REPLACE TABLE rejected_rows AS
SELECT id AS raw_text, 'not a loan: id is not a number' AS reason
FROM raw_loans
WHERE try_cast(id AS BIGINT) IS NULL;

-- Snapshot = latest payment month in the data, not a hard-coded date.
CREATE OR REPLACE TABLE snapshot AS
SELECT max(strptime(last_pymnt_d, '%b-%Y'))::DATE AS snapshot_month
FROM raw_loans
WHERE try_cast(id AS BIGINT) IS NOT NULL;

CREATE OR REPLACE TABLE loans AS
WITH typed AS (
    SELECT
        id::BIGINT                                        AS loan_id,
        strptime(issue_d, '%b-%Y')::DATE                  AS issue_month,
        regexp_extract(term, '(\d+)', 1)::INTEGER         AS term_months,
        loan_status,
        starts_with(loan_status, 'Does not meet')         AS is_policy_exception,
        application_type,

        loan_amnt::DOUBLE                                 AS loan_amnt,
        funded_amnt::DOUBLE                               AS funded_amnt,
        purpose,
        CASE WHEN home_ownership IN ('MORTGAGE', 'RENT', 'OWN')
             THEN home_ownership ELSE 'OTHER' END         AS home_ownership,
        CASE WHEN emp_length = '< 1 year' THEN 0
             ELSE regexp_extract(emp_length, '(\d+)', 1)::INTEGER
        END                                               AS emp_length_years,
        annual_inc::DOUBLE                                AS annual_inc,
        annual_inc_joint::DOUBLE                          AS annual_inc_joint,
        verification_status,
        -- -1 and 999 are placeholder codes, not real ratios
        CASE WHEN dti::DOUBLE < 0 OR dti::DOUBLE >= 999
             THEN NULL ELSE dti::DOUBLE END               AS dti,
        dti_joint::DOUBLE                                 AS dti_joint,
        addr_state,
        fico_range_low::DOUBLE                            AS fico_low,
        fico_range_high::DOUBLE                           AS fico_high,
        strptime(earliest_cr_line, '%b-%Y')::DATE         AS earliest_credit_month,
        delinq_2yrs::DOUBLE                               AS delinq_2yrs,
        inq_last_6mths::DOUBLE                            AS inq_last_6mths,
        mths_since_last_delinq::DOUBLE                    AS mths_since_last_delinq,
        mths_since_last_record::DOUBLE                    AS mths_since_last_record,
        open_acc::DOUBLE                                  AS open_acc,
        total_acc::DOUBLE                                 AS total_acc,
        pub_rec::DOUBLE                                   AS pub_rec,
        pub_rec_bankruptcies::DOUBLE                      AS pub_rec_bankruptcies,
        revol_bal::DOUBLE                                 AS revol_bal,
        revol_util::DOUBLE                                AS revol_util,
        bc_util::DOUBLE                                   AS bc_util,
        mort_acc::DOUBLE                                  AS mort_acc,
        acc_open_past_24mths::DOUBLE                      AS acc_open_past_24mths,
        avg_cur_bal::DOUBLE                               AS avg_cur_bal,
        tot_cur_bal::DOUBLE                               AS tot_cur_bal,
        tot_hi_cred_lim::DOUBLE                           AS tot_hi_cred_lim,
        percent_bc_gt_75::DOUBLE                          AS percent_bc_gt_75,
        mo_sin_old_rev_tl_op::DOUBLE                      AS mo_sin_old_rev_tl_op,
        mths_since_recent_inq::DOUBLE                     AS mths_since_recent_inq,

        int_rate::DOUBLE                                  AS int_rate,
        installment::DOUBLE                               AS installment,
        grade,
        sub_grade,

        strptime(last_pymnt_d, '%b-%Y')::DATE             AS last_payment_month,
        out_prncp::DOUBLE                                 AS outstanding_principal,
        total_rec_prncp::DOUBLE                           AS principal_received,
        total_rec_int::DOUBLE                             AS interest_received,
        recoveries::DOUBLE                                AS recoveries,
        collection_recovery_fee::DOUBLE                   AS recovery_fee
    FROM raw_loans
    WHERE try_cast(id AS BIGINT) IS NOT NULL
)
SELECT
    typed.*,
    year(issue_month)                                     AS issue_year,
    -- For a joint application, dti and annual_inc describe one borrower only.
    CASE WHEN application_type = 'Joint App' THEN annual_inc_joint
         ELSE annual_inc END                              AS annual_inc_combined,
    CASE WHEN application_type = 'Joint App' THEN dti_joint
         ELSE dti END                                     AS dti_combined,
    -- Outcome groups:
    --   BAD           charged off, or in default at the snapshot
    --   GOOD          fully paid
    --   ACTIVE        still being repaid on time, result not known yet
    --   INDETERMINATE late or in grace period, result not known yet
    CASE
        WHEN loan_status LIKE '%Charged Off' OR loan_status = 'Default' THEN 'BAD'
        WHEN loan_status LIKE '%Fully Paid'                             THEN 'GOOD'
        WHEN loan_status = 'Current'                                    THEN 'ACTIVE'
        WHEN loan_status LIKE 'Late%' OR loan_status = 'In Grace Period' THEN 'INDETERMINATE'
    END                                                   AS outcome,
    -- Matured = term + 6 months had passed by the snapshot. A loan is charged off
    -- about 5 months after its last payment, so at term end some results are unknown.
    issue_month + to_months(term_months + 6) <= snapshot_month AS is_matured,
    datediff('month', issue_month, snapshot_month)        AS months_on_book_max,
    -- Principal lost on bad loans after recoveries, net of collection fees.
    -- Negative for 87 loans whose recoveries exceed the unpaid principal (about
    -- -75,600 in total). For the 40 'Default' loans the whole unpaid balance
    -- is counted as lost.
    CASE WHEN outcome = 'BAD'
         THEN funded_amnt - principal_received - (recoveries - recovery_fee)
         ELSE 0 END                                       AS net_principal_loss
FROM typed CROSS JOIN snapshot;

-- Three views keep model inputs apart from information a lender would not have.

-- Known when the customer applies: allowed as scorecard inputs.
-- loan_id, issue_month and issue_year are keys, not inputs.
CREATE OR REPLACE VIEW loan_application AS
SELECT
    loan_id, issue_month, issue_year, term_months, application_type,
    loan_amnt, purpose, home_ownership, emp_length_years,
    annual_inc_combined, verification_status, dti_combined, addr_state, fico_low, fico_high,
    datediff('month', earliest_credit_month, issue_month) AS credit_history_months,
    delinq_2yrs, inq_last_6mths, mths_since_last_delinq, mths_since_last_record,
    open_acc, total_acc, pub_rec, pub_rec_bankruptcies, revol_bal, revol_util, bc_util,
    mort_acc, acc_open_past_24mths, avg_cur_bal, tot_cur_bal, tot_hi_cred_lim,
    percent_bc_gt_75, mo_sin_old_rev_tl_op, mths_since_recent_inq
FROM loans;

-- LendingClub's own risk assessment: benchmark only, never a scorecard input.
CREATE OR REPLACE VIEW loan_lender_assessment AS
SELECT loan_id, int_rate, installment, grade, sub_grade
FROM loans;

-- Known only after the loan was granted: target, losses and filters, never an input.
-- is_policy_exception belongs here because it is read from the final loan status.
CREATE OR REPLACE VIEW loan_outcome AS
SELECT
    loan_id, loan_status, outcome, is_policy_exception, is_matured, months_on_book_max,
    last_payment_month, funded_amnt, outstanding_principal, principal_received,
    interest_received, recoveries, recovery_fee, net_principal_loss
FROM loans;

-- Which loans build, check and finally test the scorecard.
-- Scope: matured 36-month loans to individual borrowers with a known result.
-- 60-month loans are out of scope, so the scorecard must not be used for them.
CREATE OR REPLACE VIEW scorecard_sample AS
SELECT
    loan_id,
    CASE WHEN issue_year BETWEEN 2011 AND 2013 THEN 'development'
         WHEN issue_year = 2014                THEN 'validation'
         WHEN issue_year = 2015                THEN 'final_test' END AS sample,
    (outcome = 'BAD')::INTEGER                 AS is_bad
FROM loans
WHERE term_months = 36
  AND application_type = 'Individual'
  AND NOT is_policy_exception
  AND is_matured
  AND outcome IN ('GOOD', 'BAD')
  AND issue_year BETWEEN 2011 AND 2015;
