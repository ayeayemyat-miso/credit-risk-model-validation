-- 04_vintage_analysis.sql
-- A vintage is all loans granted in the same year. Loans outside the credit
-- policy (2007-2010 only) are left out; 06_portfolio_summary.sql counts them.

-- bad_rate_to_date is final only where fully_matured is true. For younger
-- vintages it is still rising, so do not read a low value as better credit.
CREATE OR REPLACE TABLE rpt_vintage_summary AS
SELECT
    issue_year,
    term_months,
    count(*)                                              AS loans,
    sum(funded_amnt)                                      AS funded_amount,
    count(*) FILTER (outcome = 'BAD')                     AS bad_loans,
    count(*) FILTER (outcome = 'BAD') / count(*)          AS bad_rate_to_date,
    sum(net_principal_loss) / sum(funded_amnt)            AS net_loss_rate_to_date,
    count(*) FILTER (outcome IN ('GOOD', 'BAD')) / count(*) AS pct_resolved,
    bool_and(is_matured)                                  AS fully_matured
FROM loans
WHERE NOT is_policy_exception
GROUP BY issue_year, term_months
ORDER BY issue_year, term_months;

-- Cumulative bad rate by months on book (MOB).
-- The data has no charge-off date. Proxy: last payment month + 6 months, or
-- month 6 when no payment was ever made, and never later than the snapshot.
--
-- Where each curve stops:
--   fully matured vintage: at its last bad loan, so it ends at the final bad rate
--   younger vintage: at the last month that every loan in it has reached
-- bad_loans_not_plotted counts known bad loans after that month.
-- Vintages with fewer than 12 months for every loan are not shown.
CREATE OR REPLACE TABLE rpt_vintage_curve AS
WITH base AS (
    SELECT
        issue_year, term_months, is_matured, months_on_book_max,
        CASE WHEN outcome = 'BAD' THEN least(
            coalesce(datediff('month', issue_month, last_payment_month), 0) + 6,
            months_on_book_max
        ) END AS bad_mob
    FROM loans
    WHERE NOT is_policy_exception
),
vintage AS (
    SELECT
        issue_year, term_months,
        count(*)                AS loans,
        count(bad_mob)          AS bad_loans,
        bool_and(is_matured)    AS fully_matured,
        CASE WHEN bool_and(is_matured) THEN greatest(max(bad_mob), term_months)
             ELSE min(months_on_book_max) END AS last_mob
    FROM base
    GROUP BY issue_year, term_months
    HAVING min(months_on_book_max) >= 12
),
grid AS (
    SELECT *, unnest(generate_series(0, last_mob))::INTEGER AS mob
    FROM vintage
),
bad_by_month AS (
    SELECT issue_year, term_months, bad_mob AS mob, count(*) AS new_bad_loans
    FROM base
    WHERE bad_mob IS NOT NULL
    GROUP BY ALL
),
cumulative AS (
    SELECT
        grid.*,
        coalesce(new_bad_loans, 0) AS new_bad_loans,
        sum(coalesce(new_bad_loans, 0)) OVER (
            PARTITION BY issue_year, term_months ORDER BY mob)::BIGINT AS cumulative_bad_loans
    FROM grid LEFT JOIN bad_by_month USING (issue_year, term_months, mob)
)
SELECT
    issue_year, term_months, mob, loans, new_bad_loans, cumulative_bad_loans,
    cumulative_bad_loans / loans AS cumulative_bad_rate,
    fully_matured,
    bad_loans - max(cumulative_bad_loans) OVER (
        PARTITION BY issue_year, term_months) AS bad_loans_not_plotted
FROM cumulative
ORDER BY issue_year, term_months, mob;
