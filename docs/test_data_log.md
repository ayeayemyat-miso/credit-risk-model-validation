# Test Data Log

Samples (view `scorecard_sample`): matured 36-month loans to individual borrowers.

| Sample | Issued | Use |
|---|---|---|
| Development | 2011 to 2013 | choose variables and bins, fit models |
| Validation | 2014 | compare models, choose settings |
| Final test | January to September 2015 | one final check, after every choice is fixed |

This log covers what we know was looked at. It was completed after a review found gaps in the first version.

## Looks at 2014

2014 was the test set of the earlier hazard model, so it is no longer untouched.

| Date | What was seen |
|---|---|
| October 2026 | Earlier project: 12-month AUC 0.687, Gini 0.374, KS 0.289; 36-month AUC 0.668; calibration by decile and sub-grade; LGD error |
| 2026-12-23 | The same 12-month metrics recalculated from the stored scores |
| 2026-12-23 | Vintage reports: bad rate, net loss rate and monthly curve, by term |
| 2026-12-23 | Scorecard sample: 22,315 bad of 162,570 (13.7%) |
| 2026-12-23 | An early segment report pooled 2007 to 2016 loans, 2014 included. It was replaced by a development-only version |
| 2026-12-23 | Review 1: `int_rate` alone has AUC 0.692 against 0.687 for the full model; difference not statistically significant |
| 2026-12-23 | Review 1: with early payers included, 12-month bad rate 1.74% instead of 1.99%; top decile 6.21% predicted, 4.23% observed |
| 2026-12-23 | Review 2: 12-month AUC by term, model against `int_rate` alone: 0.691 and 0.693 (36 months), 0.662 and 0.691 (60 months) |
| 2026-12-23 | Scorecard validation, run as planned in `docs/validation_plan.md`: scorecard, challenger and benchmarks, all reports in `reports/validation/validation/`. The cut-off was chosen here. The run was repeated to check the code and the figures; nothing was changed in response |
| 2026-12-23 | Review 3: all 2014 reports rebuilt and recalculated; many test runs on altered copies; one run with a recalibrated constant and one with other challenger settings (AUC 0.645). New figures: the cut-off at costs from 3% to 9% with 0, 5 and 12 months of extra funding, and its variation over 1,000 resamples (510 in 60%, 520 in 34%, 500 in 6%). The cost range was then added to the reports |

## Looks at 2015

**2015 has now been used for the final test and cannot serve as an untouched sample again.** Before that test, no model or single variable had been evaluated on 2015 loans alone, but the overall bad rate level of 2015 was already known.

| Date | What was seen |
|---|---|
| 2026-12-23 | Vintage reports: bad rate, net loss rate and monthly curve for the whole year, by term |
| 2026-12-23 | An early segment report pooled 2007 to 2016 loans, 2015 included |
| 2026-12-23 | Review 1: bad rate and unresolved share of 36-month loans by issue month |
| 2026-12-23 | Review 2: 137 final test loans went bad without any payment |
| 2026-12-23 | **Final test**, run once after the model, cut-off and recalibration choice were saved: all reports in `reports/validation/final_test/`. No choice was changed afterwards |
| 2026-12-23 | Headline figures recalculated with separate code. One extra figure, after the fact: the 2015 ratio if the constant had been recalibrated on 2014 (0.90) |
| 2026-12-23 | Review 3: published 2015 reports rebuilt and recalculated; challenger refitted. Arithmetic on published tables: results at other costs, by 10-point band, and the cut-offs that would pass the planned test. No new model, cut-off or segment was tried on 2015 loans |
