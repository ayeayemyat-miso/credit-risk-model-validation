# Validation Plan

Written on 2026-12-23, before any scorecard or challenger result on 2014 or 2015 was seen. It adds to the limits in `docs/scorecard_decisions.md`.

Scorecard under test: `models/scorecard.json`, SHA-256 `098771190fe0778cdf2031f704d1c7d634670e453b6d737927e05e8c565126ba`.

## Challenger

Gradient boosted trees on the same 16 candidate variables, each allowed to move risk only in the direction set in advance. Settings were chosen on 2013 with models fitted on 2011-2012: AUC 0.650, against 0.639 for the scorecard built the same way.

**Rule:** the scorecard stays the recommended model unless the challenger's AUC on 2014 is higher by at least 0.02 and the 95% confidence interval of the difference is above zero. A smaller gain does not justify a model that is harder to explain to a declined applicant.

## Cut-off

- Result per loan = interest received - net loss of principal - yearly cost x average balance.
- **Yearly cost: 7% of the balance.** This is an assumption of this project (3% funding, 2% running costs, 2% return on capital), not LendingClub data. 3% and 5% are also shown.
- **Rule:** the cut-off, in steps of 10 points, with the highest total result on 2014 loans at a 7% cost.
- On development loans this rule gives 480.

## Use of each sample

| Sample | Use |
|---|---|
| 2014 | compare models, apply the limits, choose the cut-off, recalibrate the constant if the limits say so |
| January to September 2015 | one final run, after the cut-off and constant are saved in `models/policy.json` |

On 2015 the same limits apply. The cut-off holds if the loans it declines would, together, still have lost money after the 7% cost.

Segments with at least 1,000 loans are flagged for comment when their AUC is below 0.58 or predicted / observed bad rate is outside 0.80 to 1.20. Flags do not change the model.

## Choices fixed after 2014 and before 2015

Written on 2026-12-23, after the 2014 run and before the 2015 run. Nothing above this line was changed.

- **Recommended model:** the scorecard. The challenger's AUC on 2014 is higher by 0.010 (95% interval 0.009 to 0.012), below the 0.02 required.
- **Recalibration:** none. Predicted / observed is 0.93, inside 0.90 to 1.10. It fell from 0.99 in the first quarter to 0.89 in the fourth, so under-prediction in 2015 would be no surprise.
- **Cut-off:** 510, which approves 62% of 2014 loans. The result is almost flat from 500 to 520. It depends strongly on the assumed cost: the same rule gives 470 at a 5% cost and 450 at 3%.

## Notes added after the review

Written on 2026-12-23, after the 2015 results. They explain the plan and change no rule.

- The order of the steps above is this project's own record. There are no commits to prove it, and this file was last saved after the 2014 run to add the section above.
- The 0.02 rule for the challenger was set when its lead on 2013 was already known to be 0.011.
- The overall bad rate of 2015 was already known, so that check was not blind.
- The test planned for the cut-off was weak: almost any cut-off would have passed it in a year when the whole portfolio fell short of the 7% cost.
- The net result leaves out the cost of funding bad loans after their last payment, so it looks slightly too good.
- `models/policy.json` now also records the challenger settings, and saved choices can no longer be replaced by a rerun. The cut-off and constant are unchanged.
