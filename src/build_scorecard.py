"""Fit the scorecard on the development sample (2011-2013) and save it.

Run from the project root, after src/sql_layer.py:
    python src/build_scorecard.py

Writes  models/scorecard.json and reports/scorecard/*.csv
The 2014 and 2015 samples are not read here; they belong to the validation step.
"""

import duckdb
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from scorecard import Candidate, build_scorecard, probability_of_bad
from sql_layer import DB, ROOT

MODEL = ROOT / "models" / "scorecard.json"
REPORT_DIR = ROOT / "reports" / "scorecard"

# The direction of each variable was fixed from credit judgement, not from the fit.
CANDIDATES = [
    Candidate("fico_low", "FICO score", "low",
              "FICO score is below the average for approved loans"),
    Candidate("loan_to_income", "Loan amount / annual income", "high",
              "Loan is larger, relative to income, than the average approved loan"),
    Candidate("annual_inc_combined", "Annual income (USD)", "low",
              "Income is below the average for approved loans"),
    Candidate("dti_combined", "Debt-to-income ratio (%)", "high",
              "Debt payments take a larger share of income than the average approved loan"),
    Candidate("revol_util", "Credit card utilisation (%)", "high",
              "Credit card balances are close to their limits"),
    Candidate("inq_last_6mths", "Credit enquiries in last 6 months", "high",
              "One or more credit applications in the last 6 months"),
    Candidate("credit_history_months", "Length of credit history (months)", "low",
              "Credit history is shorter than the average for approved loans"),
    Candidate("total_acc", "Credit accounts ever held", "low", "Few credit accounts held to date"),
    Candidate("emp_length_years", "Years in current job", "low",
              "Short or unconfirmed employment history"),
    Candidate("delinq_2yrs", "Late payments (30+ days) in last 2 years", "high",
              "Recent late payments on other credit"),
    Candidate("mths_since_last_delinq", "Months since last late payment", "low",
              "Late payment in the credit history"),
    Candidate("pub_rec", "Adverse public records", "high", "Adverse public record"),
    Candidate("pub_rec_bankruptcies", "Bankruptcies on record", "high", "Bankruptcy on record"),
    Candidate("open_acc", "Open credit accounts", "high", "Many open credit accounts"),
    Candidate("purpose", "Loan purpose", "category",
              "Loans for this purpose have defaulted more often than average"),
    Candidate("home_ownership", "Home ownership", "category",
              "Renting, or housing that is neither owned nor mortgaged"),
]

# Known at application but deliberately not offered to the model.
EXCLUDED = {
    "loan_amnt": "larger loans look safer only because the lender gave them to stronger "
                 "customers; loan_to_income is used instead",
    "revol_bal": "no clear direction: high balances also reflect high incomes",
    "fico_high": "same information as fico_low",
    "verification_status": "result of the lender's own checks, not a fact about the applicant",
    "addr_state": "location is not a fair or transferable reason to refuse credit",
    "mths_since_last_record": "missing for 91% of loans; pub_rec covers it",
    "bureau fields that start in 2012": "mort_acc, bc_util, acc_open_past_24mths, percent_bc_gt_75, "
                                        "mths_since_recent_inq, tot_cur_bal, avg_cur_bal, "
                                        "tot_hi_cred_lim and mo_sin_old_rev_tl_op are missing for "
                                        "older loans, so they would measure the year, not the risk",
}


def load_development():
    with duckdb.connect(str(DB), read_only=True) as con:
        data = con.execute("""
            SELECT a.*, b.int_rate AS benchmark_int_rate, s.is_bad
            FROM scorecard_sample s
            JOIN loan_application a USING (loan_id)
            JOIN loan_lender_assessment b USING (loan_id)
            WHERE s.sample = 'development'
            ORDER BY loan_id""").df()
    return add_derived(data)


def add_derived(data):
    """Loan size relative to income. Zero income gives a missing value, not infinity."""
    income = data["annual_inc_combined"].where(data["annual_inc_combined"] > 0)
    return data.assign(loan_to_income=data["loan_amnt"] / income)


def discrimination(is_bad, risk):
    fpr, tpr, _ = roc_curve(is_bad, risk)
    auc = roc_auc_score(is_bad, risk)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": float((tpr - fpr).max())}


def points_report(card):
    rows = []
    for c in card.characteristics:
        for label, loans, bad, woe, points in zip(c.bin_labels(), c.loans, c.bad, c.woe, c.points):
            rows.append({"variable": c.name, "label": c.label, "bin": label, "loans": loans,
                         "share_of_loans": loans / sum(c.loans), "bad_rate": bad / loans,
                         "woe": woe, "points": points})
    return pd.DataFrame(rows)


def score_band_report(score, is_bad):
    """Ten equal-sized groups by score, with predicted and observed bad rates."""
    band = pd.qcut(score.rank(method="first"), 10, labels=False) + 1
    frame = pd.DataFrame({"score_band": band, "score": score, "is_bad": is_bad,
                          "predicted": probability_of_bad(score)})
    return frame.groupby("score_band").agg(
        loans=("score", "size"), lowest_score=("score", "min"), highest_score=("score", "max"),
        predicted_bad_rate=("predicted", "mean"), observed_bad_rate=("is_bad", "mean")).reset_index()


def development_check(data):
    """Build on 2011-2012 only and test on 2013: a time test inside the development data."""
    early, late = data[data.issue_year <= 2012], data[data.issue_year == 2013]
    card = build_scorecard(early, early.is_bad, CANDIDATES)
    rows = []
    for sample, frame in (("built on 2011-2012", early), ("tested on 2013", late)):
        for name, risk in (("scorecard", -card.score(frame)),
                           ("FICO score alone", -frame.fico_low),
                           ("LendingClub interest rate (benchmark)", frame.benchmark_int_rate)):
            rows.append({"sample": sample, "model": name, "loans": len(frame),
                         "bad_rate": frame.is_bad.mean()} | discrimination(frame.is_bad, risk))
    return card, pd.DataFrame(rows), score_band_report(card.score(late), late.is_bad)


# Made-up applicants, used to show how a score is explained.
EXAMPLES = pd.DataFrame([
    {"applicant": "A (strong)", "fico_low": 770, "annual_inc_combined": 95000, "loan_amnt": 10000,
     "dti_combined": 7, "revol_util": 15, "inq_last_6mths": 0, "credit_history_months": 260,
     "total_acc": 30, "emp_length_years": 10, "purpose": "car", "home_ownership": "MORTGAGE"},
    {"applicant": "B (average)", "fico_low": 700, "annual_inc_combined": 60000, "loan_amnt": 12000,
     "dti_combined": 17, "revol_util": 55, "inq_last_6mths": 1, "credit_history_months": 170,
     "total_acc": 22, "emp_length_years": 5, "purpose": "debt_consolidation", "home_ownership": "RENT"},
    {"applicant": "C (weak)", "fico_low": 665, "annual_inc_combined": 38000, "loan_amnt": 14000,
     "dti_combined": 24, "revol_util": 90, "inq_last_6mths": 2, "credit_history_months": 70,
     "total_acc": 8, "emp_length_years": None, "purpose": "debt_consolidation", "home_ownership": "RENT"},
])


def example_report(card):
    frame = add_derived(EXAMPLES)
    score = card.score(frame)
    return pd.DataFrame({"applicant": frame.applicant, "score": score,
                         "estimated_bad_rate": probability_of_bad(score),
                         "reasons": card.reasons(frame).str.join("; ")})


def main():
    data = load_development()
    print(f"Development loans: {len(data):,}; bad rate {data.is_bad.mean():.2%}")
    check_card, check, check_bands = development_check(data)
    card = build_scorecard(data, data.is_bad, CANDIDATES)

    MODEL.parent.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    card.save(MODEL)
    reports = {
        "variable_selection": pd.DataFrame(card.selection),
        "variables_excluded": pd.DataFrame(EXCLUDED.items(), columns=["variable", "reason"]),
        "scorecard_points": points_report(card),
        "example_applicants": example_report(card),
        "time_check_2013": check,
        "time_check_2013_bands": check_bands,
    }
    for name, frame in reports.items():
        frame.to_csv(REPORT_DIR / f"{name}.csv", index=False)
        print(f"\n{name}\n{frame.round(4).to_string(index=False)}")
    print("\nUsed in the 2011-2012 build:", [c.name for c in check_card.characteristics])
    print("Coefficients:", {c.name: round(c.coefficient, 3) for c in card.characteristics})
    score = card.score(data)
    print("Score range:", int(score.min()), "to", int(score.max()), "median", int(score.median()))


if __name__ == "__main__":
    main()
