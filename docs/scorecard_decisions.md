# Scorecard Decisions

Choices that shaped the scorecard, including those a reviewer may question. Written on 2026-12-23, before any scorecard result on 2014 or 2015 was seen.

## What was decided after seeing 2013

2013 is part of the development sample, so the 2013 time check is a check, not an untouched test.

- **Variables:** all candidates were first explored on 2011 to 2013 together.
- **Information value cut-off:** first 0.01, then raised to 0.02 after the 2013 result had been seen. The 2011-2012 build selects the same seven variables either way, so the 2013 result did not change. The final scorecard went from eleven variables to nine.
- **Reason texts:** reworded after a review found some untrue, for example "several recent applications" for one application. The points did not change.

## Seven variables tested, nine in the final scorecard

The 2013 check tests a card built on 2011-2012, which selects seven variables. The final card is built on 2011 to 2013 and adds `home_ownership` and `credit_history_months`. **The nine-variable card has no out-of-time result yet.** (Added later: it was tested on 2014 and 2015, see `docs/validation_results.md`.)

## Weak variables kept

Coefficients refitted by year with the final bins. They should be negative.

| Variable | 2011 | 2012 | 2011-2012 | 2013 |
|---|---:|---:|---:|---:|
| `credit_history_months` | +0.06 (p 0.8) | -0.01 (p 0.9) | +0.01 (p 0.9) | -0.35 (p < 0.001) |
| `home_ownership` | +0.08 (p 0.6) | -0.26 (p 0.002) | -0.19 (p 0.01) | -0.57 (p < 0.001) |
| `dti_combined` | -0.06 (p 0.7) | -0.20 (p 0.007) | -0.19 (p 0.006) | -0.66 (p < 0.001) |

`credit_history_months` is the weakest: only 2013 supports it, and its information value of 0.0201 barely passes the cut-off. A review recommended dropping it. It was kept because it passes the rules as written, its direction makes credit sense, and it moves a score by at most 7 points. If it fails on 2014, that is a finding to report, not a reason to change the card quietly. (Added later: it kept the right sign and was significant in both 2014 and 2015.)

## Rules for the 2014 validation

The scorecard is frozen; a test fails if its variables, bins or points change.

The 2014 bad rate (13.7%) was already known when these limits were set, and the average development prediction is 12.4%. The overall calibration check is therefore not blind, and some under-prediction is expected. The ranking limits were set without any 2014 scorecard result, but knowing that the interest rate alone reached an AUC of 0.692 for 12-month default.

| Check | Acceptable | Needs explanation | Not acceptable |
|---|---|---|---|
| Overall predicted / observed bad rate | 0.90 to 1.10 | 0.80 to 0.90 or 1.10 to 1.20 | outside 0.80 to 1.20 |
| Predicted / observed in each of ten score bands | 0.80 to 1.20 in all | outside in one or two | outside in three or more |
| AUC, compared with 0.652 on development | fall of up to 0.03 | fall of 0.03 to 0.05 | fall above 0.05 |
| Order of the ten bands | no reversals | one | two or more |
| Score shift (PSI) | below 0.10 | 0.10 to 0.25 | above 0.25 |

These limits are judgement and common practice, not regulation.

**Recalibration:** if the overall ratio is outside 0.90 to 1.10, only the constant is changed, using 2014, and both versions are reported. The recalibrated card is then judged on the 2015 final test. Points between bins and the choice of variables do not change.

## Known weaknesses

- **Calibration by year:** in 2013 the 2011-2012 card predicted 13.5% bad against 12.3% observed, and was too high in all ten bands. Development bad rates were 10.6%, 13.6% and 12.3% in 2011, 2012 and 2013, so the level depends on the years used.
- **Whole points:** rounding lowers the average prediction from 12.52% to 12.36%.
- **Missing values:** where fewer than 1% are missing, they take the riskiest bin and are not counted in that bin's published totals. In development this affects 104 loans without card utilisation. It is a cautious policy, not a finding: 13.5% of them went bad, close to average.
- **Overlapping reasons:** income affects three inputs (income, loan to income, debt to income), so one cause can fill several of the four reasons.
- **Category order:** the direction of numeric variables was set in advance. The order of `purpose` and `home_ownership` groups comes from the data, and some groups are small.

## Fairness and explanation limits

- The data has no protected characteristics such as age, sex or ethnicity, so the scorecard **cannot be tested for discrimination**.
- Some inputs may stand in for them: length of credit history for age, housing status for age or wealth, and loan purposes such as medical or wedding for health or marital status. State was left out for this kind of reason.
- Reasons compare the applicant with the average approved loan. "Income is below the average" does not mean a low income in general.
- The reasons show how the score works. They have not been checked against the legal requirements for refusal letters in any country.
