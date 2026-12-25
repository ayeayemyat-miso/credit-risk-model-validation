-- 05_default_rates.sql
-- Bad rate by segment, for the scorecard DEVELOPMENT sample only (2011-2013).
-- Validation and final test loans are left out on purpose: these tables guide
-- the choice of variables and bins, and that must not use test data.

CREATE OR REPLACE TABLE rpt_default_rate_by_segment AS
WITH base AS (
    SELECT loans.*, is_bad
    FROM loans JOIN scorecard_sample USING (loan_id)
    WHERE sample = 'development'
),
segments AS (
    SELECT 'lendingclub_grade' AS dimension, grade AS segment, is_bad FROM base
    UNION ALL SELECT 'purpose', purpose, is_bad FROM base
    UNION ALL SELECT 'home_ownership', home_ownership, is_bad FROM base
    UNION ALL SELECT 'verification_status', verification_status, is_bad FROM base
    UNION ALL SELECT 'fico_band',
        CASE WHEN fico_low < 660 THEN 'below 660'
             WHEN fico_low < 680 THEN '660-679'
             WHEN fico_low < 700 THEN '680-699'
             WHEN fico_low < 720 THEN '700-719'
             WHEN fico_low < 740 THEN '720-739'
             ELSE '740+' END, is_bad FROM base
    UNION ALL SELECT 'dti_band',
        CASE WHEN dti_combined IS NULL THEN 'missing'
             WHEN dti_combined < 10 THEN '00-10'
             WHEN dti_combined < 20 THEN '10-20'
             WHEN dti_combined < 30 THEN '20-30'
             ELSE '30+' END, is_bad FROM base
    UNION ALL SELECT 'income_band',
        CASE WHEN annual_inc_combined IS NULL THEN 'missing'
             WHEN annual_inc_combined < 40000 THEN '1: under 40k'
             WHEN annual_inc_combined < 60000 THEN '2: 40-60k'
             WHEN annual_inc_combined < 90000 THEN '3: 60-90k'
             ELSE '4: 90k+' END, is_bad FROM base
)
SELECT
    dimension,
    segment,
    count(*)                                                    AS loans,
    sum(is_bad)                                                 AS bad_loans,
    avg(is_bad)                                                 AS bad_rate,
    count(*) / sum(count(*)) OVER (PARTITION BY dimension)      AS share_of_loans,
    avg(is_bad) / (sum(sum(is_bad)) OVER (PARTITION BY dimension)
                   / sum(count(*)) OVER (PARTITION BY dimension)) AS relative_risk
FROM segments
GROUP BY dimension, segment
ORDER BY dimension, segment;
