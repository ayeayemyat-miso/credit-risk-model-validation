"""Checks on the fitted scorecard and the development data it came from."""
import numpy as np
import pandas as pd
import pytest

import build_scorecard as bs
from scorecard import Scorecard, probability_of_bad
from sql_layer import DB

pytestmark = pytest.mark.skipif(not (DB.exists() and bs.MODEL.exists()),
                                reason="run src/sql_layer.py and src/build_scorecard.py first")


@pytest.fixture(scope="module")
def data():
    return bs.load_development()


@pytest.fixture(scope="module")
def card():
    return Scorecard.load(bs.MODEL)


def test_only_development_loans_are_read(data):
    assert len(data) == 157_993 and data.is_bad.sum() == 19_780
    assert data.issue_year.min() == 2011 and data.issue_year.max() == 2013


def test_no_lender_assessment_or_outcome_is_offered():
    offered = {c.name for c in bs.CANDIDATES}
    assert not offered & {"int_rate", "benchmark_int_rate", "grade", "sub_grade", "installment", "is_bad"}
    assert not offered & set(bs.EXCLUDED)


def test_saved_scorecard_matches_a_fresh_build(data, card):
    fresh = bs.build_scorecard(data, data.is_bad, bs.CANDIDATES)
    assert fresh.score(data).equals(card.score(data))


def test_bin_counts_match_the_data(data, card):
    for c in card.characteristics:
        known = data[c.name].notna()
        if not c.has_missing_bin:
            assert (~known).mean() < 0.01
            assert set(c.bin_index(data[c.name][~known])) <= {int(np.argmin(c.woe))}
            index, is_bad = c.bin_index(data[c.name][known]), data.is_bad[known]
        else:
            index, is_bad = c.bin_index(data[c.name]), data.is_bad
        assert np.bincount(index, minlength=len(c.loans)).tolist() == c.loans
        assert np.bincount(index, is_bad, minlength=len(c.loans)).astype(int).tolist() == c.bad


def test_average_prediction_matches_the_bad_rate(data, card):
    assert probability_of_bad(card.score(data)).mean() == pytest.approx(data.is_bad.mean(), abs=0.002)


def test_published_points_match_the_model(card):
    published = pd.read_csv(bs.REPORT_DIR / "scorecard_points.csv")
    assert published.points.tolist() == [p for c in card.characteristics for p in c.points]


# The values below were re-derived in an audit with separate code (scipy and scikit-learn).
# They also freeze the scorecard: it must not change once 2014 results have been seen.

FROZEN_BINS = {
    "fico_low": ([675, 700, 715, 740, 765], [39, 51, 65, 76, 90, 111]),
    "annual_inc_combined": ([42000, 50000, 63968, 78000, 91000], [43, 51, 57, 62, 68, 76]),
    "loan_to_income": ([0.15625, 0.228571, 0.266667, 0.314286], [66, 59, 55, 49, 44]),
    "dti_combined": ([8.08, 15, 18.26, 20.62, 26.94], [66, 62, 58, 55, 52, 48]),
    "revol_util": ([23.1, 44.3, 62.1, 87.3], [65, 60, 58, 56, 53]),
    "home_ownership": ([["MORTGAGE"], ["OWN"], ["OTHER", "RENT"]], [63, 56, 53]),
    "inq_last_6mths": ([1, 2, 3], [68, 54, 42, 36]),
    "purpose": ([["car", "credit_card", "home_improvement", "major_purchase"],
                 ["debt_consolidation", "house", "moving", "renewable_energy", "vacation", "wedding"],
                 ["medical", "other", "small_business"]], [68, 55, 35]),
    "credit_history_months": ([85, 141, 184, 209], [53, 56, 57, 58, 60]),
}


def test_scorecard_is_frozen(card):
    assert [c.name for c in card.characteristics] == list(FROZEN_BINS)
    for c in card.characteristics:
        bins, points = FROZEN_BINS[c.name]
        assert c.points == points
        if c.kind == "numeric":
            assert c.limits == pytest.approx(bins, rel=1e-5)
        else:
            assert c.categories == bins


def test_selection_table():
    table = pd.read_csv(bs.REPORT_DIR / "variable_selection.csv").set_index("variable")
    used = table[table.decision == "used"]
    assert used.information_value.to_dict() == {
        "fico_low": 0.1385, "annual_inc_combined": 0.0966, "loan_to_income": 0.0433,
        "dti_combined": 0.0400, "revol_util": 0.0341, "home_ownership": 0.0334,
        "inq_last_6mths": 0.0294, "purpose": 0.0257, "credit_history_months": 0.0201}
    assert used.bins.to_dict() == {name: len(points) for name, (_, points) in FROZEN_BINS.items()}
    assert table.information_value[["emp_length_years", "total_acc"]].tolist() == [0.0128, 0.0119]


def test_published_time_check():
    table = pd.read_csv(bs.REPORT_DIR / "time_check_2013.csv")
    assert table.loans.tolist() == [57_571] * 3 + [100_422] * 3
    assert table.auc.tolist() == pytest.approx([0.6584, 0.6163, 0.6268, 0.6390, 0.5931, 0.6492], abs=6e-5)
    assert table.gini.tolist() == pytest.approx([0.3169, 0.2326, 0.2536, 0.2781, 0.1862, 0.2984], abs=6e-5)
    assert table.ks.tolist() == pytest.approx([0.2317, 0.1663, 0.1865, 0.1968, 0.1397, 0.2192], abs=6e-5)
    bands = pd.read_csv(bs.REPORT_DIR / "time_check_2013_bands.csv")
    assert bands.loans.sum() == 100_422
    assert bands.predicted_bad_rate.iloc[[0, 9]].tolist() == pytest.approx([0.2600, 0.0464], abs=6e-5)
    assert bands.observed_bad_rate.iloc[[0, 9]].tolist() == pytest.approx([0.2246, 0.0414], abs=6e-5)


def test_example_applicants_are_explained(card):
    published = pd.read_csv(bs.REPORT_DIR / "example_applicants.csv", keep_default_na=False)
    fresh = bs.example_report(card)
    assert published.reasons.tolist() == fresh.reasons.tolist()
    assert published.score.tolist() == fresh.score.tolist() == [643, 516, 434]
    # Odds of 30 to 1 at 600 points, doubling every 40 points.
    assert published.estimated_bad_rate.tolist() == pytest.approx([0.0156, 0.1250, 0.3718], abs=6e-5)
    assert published.reasons.tolist() == [
        "",
        "Renting, or housing that is neither owned nor mortgaged; "
        "One or more credit applications in the last 6 months",
        "FICO score is below the average for approved loans; "
        "One or more credit applications in the last 6 months; "
        "Income is below the average for approved loans; "
        "Loan is larger, relative to income, than the average approved loan"]


def test_every_reason_given_is_true(data, card):
    """Each reason must be a true statement about every development loan that receives it."""
    truth = {
        "FICO score is below the average for approved loans": data.fico_low < data.fico_low.mean(),
        "Income is below the average for approved loans":
            data.annual_inc_combined < data.annual_inc_combined.mean(),
        "Loan is larger, relative to income, than the average approved loan":
            data.loan_to_income > data.loan_to_income.mean(),
        "Debt payments take a larger share of income than the average approved loan":
            data.dti_combined > data.dti_combined.mean(),
        "Credit card balances are close to their limits": data.revol_util > 85,
        "Credit card utilisation (%): missing or not recognised": data.revol_util.isna(),
        "Renting, or housing that is neither owned nor mortgaged":
            ~data.home_ownership.isin(["OWN", "MORTGAGE"]),
        "One or more credit applications in the last 6 months": data.inq_last_6mths >= 1,
        "Loans for this purpose have defaulted more often than average":
            data.groupby("purpose").is_bad.transform("mean") > data.is_bad.mean(),
        "Credit history is shorter than the average for approved loans":
            data.credit_history_months < data.credit_history_months.mean(),
    }
    given = card.reasons(data).explode().dropna()
    assert set(given) == set(truth)
    for text, loans in given.groupby(given):
        assert truth[text][loans.index].all(), text
