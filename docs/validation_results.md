# Validation Results

Run on 2026-12-23 under `docs/validation_plan.md`. Matured 36-month loans to individual borrowers, accepted loans only. Tables are in `reports/validation/`. The wording was corrected after a review the same day; the review changed no model, cut-off or published figure.

## Conclusion

**The scorecard's ranking was stable but modest in later years, and its default probabilities were too low for 2015.** It is suitable for ranking. Its probabilities should not be used for pricing, provisions or loss forecasts without recalibration.

| Check | Limit | 2014 | January to September 2015 |
|---|---|---|---|
| Predicted / observed bad rate | 0.90 to 1.10 | 0.93 green | **0.83 amber** |
| Score bands outside 0.80 to 1.20 | none | 0 green | **4 of 10 red** |
| Fall in AUC from 0.652 | up to 0.03 | 0.008 green | 0.007 green |
| Reversals between bands | none | 0 green | 0 green |
| Score shift (PSI) | below 0.10 | 0.005 green | 0.0004 green |

The limits test the fall in AUC, not its level. An AUC of 0.645 is modest.

## How independent the tests were

- **The overall 2015 result was not a blind test.** An earlier report already showed a 2015 bad rate of 14.9%. Together with the average development prediction of 12.4%, that pointed to a ratio of 0.83 before the test was run. The results by score band, the ranking and the segments were new.
- **The order of work rests on this project's own record.** The rules were written before the results according to that record, but there are no commits to prove it.
- **The rule for the challenger** (a gain of at least 0.02 AUC) was set when the gap on 2013 was already known to be 0.011, so the scorecard was likely to be kept.

## Model comparison

| AUC | 2014 | 2015 |
|---|---:|---:|
| Scorecard | 0.644 | 0.645 |
| Challenger (boosted trees) | 0.655 | 0.654 |
| FICO score alone | 0.595 | 0.601 |
| LendingClub interest rate (benchmark) | 0.658 | 0.677 |

- The challenger is better by about 0.01 in both years. That is real (the 95% intervals exclude zero) but below the 0.02 required, so the scorecard stays the recommended model. The rule reflects a preference for a model that is easier to explain.
- The lender's own pricing ranks better than the scorecard, and the gap grew from 0.013 to 0.032.
- The challenger's probabilities were also too low: predicted / observed was 0.94 in 2014 and 0.86 in 2015. The problem is not specific to the scorecard.

## Why the 2015 probabilities are too low

- The mix of scores is the same as in development (PSI 0.0004), yet the bad rate rose from 12.5% to 13.7% in 2014 and 14.9% in 2015. **The same score carried more risk.**
- The inputs did change, but the changes cancelled out. In 2015, applicants earned on average 3.2 fewer points for FICO and 1.3 fewer for debt-to-income, and 2.3 more for recent credit applications.
- Predicted / observed fell steadily through 2014, from 0.99 to 0.89 by quarter. The full-year figure of 0.93 passed the limit and hid the trend.
- That trend could not have been used in time. Whether a 36-month loan went bad is known only about 3.5 years after it is issued. An early signal, such as arrears in the first 6 to 12 months, would be needed.
- Calculated after the fact, so not a test result: recalibrating the constant on 2014 would have moved the 2015 ratio only from 0.83 to 0.90.
- The data does not show the cause. Changes in lending policy, in the economy or in borrower behaviour are all possible.

## Cut-off

The rule set in advance gave a cut-off of 510 on 2014. **It is an illustration of the method, not a recommended lending policy**, because it depends on an assumed cost.

| At 510 | 2014 | 2015 |
|---|---:|---:|
| Approval rate | 61.8% | 64.0% |
| Bad rate, all loans | 13.7% | 14.9% |
| Bad rate, approved loans | 9.8% | 11.0% |
| Bad loans avoided | 55.8% | 52.9% |
| Good loans declined | 35.4% | 33.1% |
| Loss of principal, approved loans: expected / actual | 4.5% / 4.7% | 4.4% / 5.5% |
| Loss of principal, all loans: expected / actual | 6.2% / 6.7% | 6.0% / 7.5% |

Result after the assumed yearly cost, USD million. The 7% consists of 3% funding, 2% running costs and a 2% target return on capital. **A negative figure at 7% means the loans did not cover all three, not that more was paid out than came back.**

| Yearly cost | 2014 declined | 2014 approved | 2015 declined | 2015 approved |
|---|---:|---:|---:|---:|
| 3% (funding only) | 25.9 | 75.5 | 10.9 | 58.1 |
| 5% (funding and running costs) | 8.7 | 40.0 | -8.7 | 13.9 |
| 7% (with target return) | -8.6 | 4.6 | -28.4 | -30.3 |

- In 2015 the approved loans covered funding and running costs but not the target return.
- **The planned test of the cut-off is weak evidence.** The declined 2015 loans did not cover the 7% cost, as required. But every cut-off from 430 to 600 would have passed the same test, because the whole 2015 portfolio fell short. Loans just above the cut-off (510 to 519) did about as badly as those just below it (500 to 509): USD -6.5 million against -7.1 million.

### How much the cut-off depends on the cost

The same rule on 2014 loans (`cutoff_by_cost.csv`):

| Yearly cost | Cut-off | Cut-off if bad loans are funded 5 more months |
|---|---:|---:|
| 3% and 4% | 450 | 450 |
| 5% | 470 | 470 |
| 6% | 490 | 500 |
| 6.5% | 500 | 500 |
| **7%** | **510** | 520 |
| 7.5% and 8% | no useful answer | no useful answer |

From 7.5% every cut-off falls short, and the rule runs to the end of its range, approving 2% of loans.

### What the result leaves out

- **The cost of funding bad loans between the last payment and write-off.** This makes the results look too good. With five more months at 7%, the 2014 result of the approved loans falls from USD 4.6 to 2.4 million.
- Origination fees, investor service fees and the time value of money.
- Applicants LendingClub refused, and other interest rates. The results cover loans it had already accepted and priced.

## Weak points found

- **Card utilisation** adds nothing once the other variables are known: refitted on 2014 its effect is not significant (p 0.06), and on 2015 it has the wrong sign (p 0.06).
- **Income** weakened: its refitted coefficient is -0.35 in 2014 and -0.20 in 2015, against -0.63 in the scorecard. In 2015, ranking is no worse without it. Loan-to-income carries part of the same information.
- **Length of credit history**, kept despite a review recommending its removal, has the right sign and is significant in both years. It adds little: ignoring it costs 0.001 of AUC.
- **Segments flagged in both years** (predicted / observed below 0.80): small business, moving, major purchase and home improvement loans. Ranking is also weak within small business loans (AUC 0.57).
- **Segments flagged in 2015 only:** incomes of USD 60,000 to 90,000 (0.80, just under the limit) and above (0.72), loans of USD 20,000 or more (0.76), car (0.74) and vacation loans (0.76). They follow from the general under-prediction, which is strongest for higher incomes and larger loans.
- **Loans grouped by LendingClub's interest rate** show risk the scorecard misses: predicted / observed runs from 1.43 for the cheapest loans to 0.60 for the most expensive in 2015.

## Recommendation

1. Use the scorecard for ranking only.
2. Recalibrate on the most recent matured loans before using any probability. Because these are always about 3.5 years old, also monitor early arrears.
3. Set the cut-off from a real lender's costs, and test the score bands just above and below it.
4. Consider refitting without card utilisation, and review income. That would be a new model and would need a new test sample, because 2015 has now been used.
