# Credit Scorecard and Model Validation

Which personal loan applicants are likely not to repay, and how far can the model be trusted? A points-based scorecard built on LendingClub loans (United States, 2011 to 2013) and tested on 2014 and 2015.

- **Ranking was stable but modest:** AUC 0.645 on 194,357 36-month loans from January to September 2015, against 0.601 for the FICO score alone and 0.677 for the lender's own interest rate.
- **Default probabilities were too low in 2015:** 12.4% predicted, 14.9% observed. The recommendation is to use the score for ranking only until it is recalibrated.
- **Live app:** [open the Streamlit app](https://credit-risk-model-validation-izfwelhcaaxuywhhhpsfrj.streamlit.app/). If it is asleep, select the button to wake it and wait a minute or so.
- **Full findings:** [validation report (Word)](reports/model_validation_report.docx).

This is a portfolio project. The data is not Irish, and this is not a regulatory IRB or IFRS 9 model.

**Tools:** SQL (DuckDB), Python (pandas, scikit-learn), Power BI, Streamlit

![Validation page: predicted and observed bad rates by score band, 2015](docs/images/app_validation.png)

## How it fits together

| Step | What it does | Where |
|---|---|---|
| 1. SQL | Loads and cleans 2.26 million loans, checks the data, builds the vintage and default rate tables | `sql/` |
| 2. Scorecard | Turns nine facts about an applicant into points, with reasons for a low score | `src/scorecard.py`, `src/build_scorecard.py` |
| 3. Validation | Compares the scorecard with a boosted-tree model on later years, and tests a cut-off | `src/challenger.py`, `src/scorecard_validation.py` |
| 4. Report | Writes the validation report from the result tables | `src/build_report.py` |
| 5. Dashboards | Streamlit app and Power BI report | `app.py`, `powerbi/` |

## Streamlit app

[Open the live app](https://credit-risk-model-validation-izfwelhcaaxuywhhhpsfrj.streamlit.app/), or run it on your own computer. That needs Python 3.12 or later (tested with 3.12 and 3.14 on Windows).

```powershell
pip install -r requirements.txt
streamlit run app.py
```

| Page | What it does |
|---|---|
| Score an applicant | Points, score and up to four reasons for lost points |
| Validation results | How the scorecard did in 2014 and 2015, and what a cut-off would do |
| Expected loss of one loan | Turns a default probability into an expected loss in three stages. A teaching example, not an IFRS 9 model |
| Irish mortgage rules | Central Bank of Ireland loan-to-income and loan-to-value limits, checked on 25 December 2026. Rules only: no default model, and no link to the US scorecard |
| Earlier version | The first version of this project, described at the end of this page |

The app reads the published reports. It needs neither the raw data nor the database.

## Power BI report

Four pages: portfolio, vintages and risk drivers use the SQL tables, and scorecard monitoring uses the Python validation results.

![Power BI vintage chart: cumulative bad rate of 36-month loans by months since issue](docs/images/powerbi_vintages.png)

*36-month loans. The report can also show 60-month loans.*

1. Open `powerbi/CreditRiskMonitoring.pbip` in Power BI Desktop.
2. In **Transform data > Edit parameters**, set `DataFolder` to the full path of this project's `reports` folder, ending with a backslash.
3. Select **Refresh**.

`tests/test_powerbi.py` checks files, columns, fields and the three bad rate formulas. The displayed figures were compared with the result tables by querying the open report, not by an automatic test.

## Scorecard

A points-based scorecard built with weight-of-evidence (WOE) bins and logistic regression on matured 36-month loans from 2011 to 2013. Higher scores are safer: 600 points mean 30 good loans per bad loan, and every 40 points double those odds.

- **Inputs:** nine facts known at application. LendingClub's own interest rate and grade are used only as a benchmark.
- **Direction set in advance for numbers:** for example, lower income may never earn more points than higher income. The order of loan purpose and housing groups comes from the data.
- **Reason codes:** each score comes with up to four reasons, where the applicant is furthest below the average approved loan. Missing information is named as missing.

### Time check on 2013

The method was repeated on 2011-2012 loans only and tested on 2013. That build selects seven of the nine variables, so **this is a check of the method, not a result for the final nine-variable scorecard**, which is tested on later years below. 2013 loans were also seen when the variables were first explored, so the check may be slightly optimistic.

| Tested on 2013 | AUC | Gini | KS |
|---|---:|---:|---:|
| Scorecard built on 2011-2012 | 0.639 | 0.278 | 0.197 |
| FICO score alone | 0.593 | 0.186 | 0.140 |
| LendingClub interest rate (benchmark) | 0.649 | 0.298 | 0.219 |

It ranks risk better than FICO alone and slightly worse than the lender's own pricing. Its predictions were about 10% too high: 13.5% bad loans predicted against 12.3% observed.

### Limits

- Card utilisation and income lost most of their value in later years. Length of credit history adds little.
- The data has no protected characteristics, so the scorecard cannot be tested for discrimination.
- A few loans with missing values are scored as the riskiest group but left out of its published counts.
- It covers accepted loans only, so it says nothing about applicants LendingClub refused, and it must not be used for 60-month loans.

The reasoning, the known weaknesses and the limits set in advance are in `docs/scorecard_decisions.md`. The points and checks are in `reports/scorecard/`.

## Validation

By this project's own record, the rules were written before the results were seen (`docs/validation_plan.md`). 2014 was used to compare models and choose the cut-off, 2015 for one final test.

| AUC | 2014 | January to September 2015 |
|---|---:|---:|
| Scorecard (nine variables) | 0.644 | 0.645 |
| Challenger (gradient boosted trees, same candidate inputs) | 0.655 | 0.654 |
| FICO score alone | 0.595 | 0.601 |
| LendingClub interest rate (benchmark) | 0.658 | 0.677 |
| Scorecard: predicted / observed bad rate | 0.93 | **0.83** |

- **Ranking was stable but modest** in both years, with no reversal between score bands. The lender's own pricing ranks better.
- **Default probabilities were too low in 2015** and failed the limits set in advance. The overall 2015 bad rate was already known, so this was not a blind test. The probabilities need recalibration before any use in pricing or loss estimates.
- **The scorecard was kept over the challenger:** the gain of about 0.01 AUC was below the 0.02 this project required to justify a model that is harder to explain.
- **Cut-off (illustration):** 510 points, chosen on 2014. In 2015 it would have approved 64% of loans, with a bad rate of 11.0% instead of 14.9%. It depends on an assumed yearly cost of 7%, including a 2% target return: at 5% the same rule gives 470. In 2015 the approved loans covered a 5% cost but not 7%.

Details, weak points and recommendations are in `docs/validation_results.md`.

## Rebuild the scorecard results

The raw file is loaded into DuckDB and cleaned with the scripts in `sql/`, which run in number order. They also produce the vintage, default rate, loan timing, missing data and portfolio reports in `reports/sql/`.

First save the raw file. It is 1.7 GB and not in this repository: save the LendingClub accepted loans file (2007 to 2018 Q4, 2,260,701 data rows; for example `accepted_2007_to_2018Q4.csv` from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)) as `data/raw/loan_data.csv`. The first load takes a few minutes.

Then run these commands, tested on Windows with Python 3.14:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
python src/sql_layer.py
python src/build_scorecard.py
python src/challenger.py
python src/scorecard_validation.py
python src/scorecard_validation.py --final-test
python src/build_report.py
python -m pytest
```

If PowerShell blocks the activation script, use `.venv\Scripts\python` in place of `python`. These commands do not rebuild the earlier version: its results are stored in `reports/` and `data/processed/`.

- **Tests:** `tests/test_sql_layer.py`, `tests/test_scorecard.py`, `tests/test_build_scorecard.py`, `tests/test_scorecard_validation.py`, `tests/test_app.py`, `tests/test_irish_mortgage.py`, `tests/test_ecl_illustration.py`, `tests/test_report.py` and `tests/test_powerbi.py` need no download. The `*_real_data.py` files are skipped until the scripts above have been run. The comparison with the older pandas code also needs `python src/data_prep.py` to be run first.
- **Test data discipline:** looks at validation and final test data are recorded in `docs/test_data_log.md`.
- **Licence:** the MIT licence covers the code, not the LendingClub data. The earlier version's five data files in `data/processed/` hold 66,688 loan records with LendingClub loan IDs and no names. The Kaggle page labels the data CC0, but its uploader also says LendingClub later added terms to its downloads and could ask for removal.

## Earlier version

The first version of this project modelled default month by month and applied it to a small sample. It is kept for reference. **Its ECL is not an allowance on the balances shown:** it is calculated from the original loan amounts (36.1 million) over the full term, while the recorded balance is only 4.4 million, and the stages were assigned at random.

| Module | Method |
|---|---|
| PD | Discrete-time logistic hazard model |
| LGD | Historical recovery-based training-mean baseline |
| EAD | Contractual amortisation schedules |
| Staging | Synthetic IFRS 9-inspired Stage 1/2 classification |
| ECL | Monthly marginal PD × LGD × EAD × discount factor |
| RWA | Hypothetical exposure-based risk weights |
| Validation | Out-of-time performance and calculation checks |
| Stress Testing | Hypothetical PD and LGD sensitivity scenarios |

### Dataset of the earlier version

- Source: LendingClub historical loan data (2007–2018Q4)
- Filtered population: 444,919 loans
- Modelling sample: **66,688 loans**
- Training: 2011–2013 vintages
- Out-of-time testing: 2014 vintage
- Current-status subset: **1,789 loans**

### Results of the earlier version

| Metric | Result |
|---|---:|
| PD ROC-AUC | 0.6871 |
| PD Gini | 0.3741 |
| PD Brier Score | 0.01947 |
| LGD MAE | 0.1106 |
| LGD RMSE | 0.1752 |
| Current selected synthetic ECL | 1,285,357 |
| Illustrative RWA (100% weight) | 4,413,626 |
| Combined adverse stress ECL increase | +67.57% |

PD validation uses 30,827 eligible out-of-time test loans. Monetary amounts are in source-currency units.

Its limits include synthetic staging, historical recovery-based LGD, contractual EAD assumptions, incomplete default follow-up, non-EIR discounting, and hypothetical risk weights and stress scenarios.
