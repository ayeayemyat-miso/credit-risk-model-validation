"""The build script's own calculations, checked on small made-up data. No download needed."""
import numpy as np
import pandas as pd
import pytest

import build_scorecard as bs
from scorecard import Characteristic, Scorecard, probability_of_bad

# The expected direction of every candidate, written out a second time on purpose.
DIRECTIONS = {
    "fico_low": "low", "loan_to_income": "high", "annual_inc_combined": "low", "dti_combined": "high",
    "revol_util": "high", "inq_last_6mths": "high", "credit_history_months": "low", "total_acc": "low",
    "emp_length_years": "low", "delinq_2yrs": "high", "mths_since_last_delinq": "low",
    "pub_rec": "high", "pub_rec_bankruptcies": "high", "open_acc": "high",
    "purpose": "category", "home_ownership": "category",
}


def test_candidates_and_their_directions():
    assert {c.name: c.risk_when for c in bs.CANDIDATES} == DIRECTIONS


def test_discrimination_by_hand():
    # Bad loans have risk 4 and 2, good loans 3, 1 and 0. Of the 6 pairs, 5 are in order.
    result = bs.discrimination([1, 0, 1, 0, 0], [4, 3, 2, 1, 0])
    assert result["auc"] == pytest.approx(5 / 6)
    assert result["gini"] == pytest.approx(2 / 3)
    # Flagging risk >= 2 catches both bad loans and one of three good loans.
    assert result["ks"] == pytest.approx(2 / 3)


def test_loan_to_income():
    frame = bs.add_derived(pd.DataFrame({"loan_amnt": [10000, 10000], "annual_inc_combined": [40000, 0]}))
    assert frame.loan_to_income[0] == 0.25 and np.isnan(frame.loan_to_income[1])


def small_card():
    return Scorecard([Characteristic(
        name="fico_low", label="FICO score", reason="low", kind="numeric", limits=[650.0, 700.0],
        categories=[], has_missing_bin=False, loans=[20, 30, 50], bad=[10, 6, 5],
        woe=[-1.0, 0.0, 1.0], iv=0.1, points=[500, 560, 600], average_points=568.0)], 0.0, [])


def test_points_report_by_hand():
    report = bs.points_report(small_card())
    assert report.bin.tolist() == ["below 650", "650 to below 700", "700 or more"]
    assert report.share_of_loans.tolist() == pytest.approx([0.2, 0.3, 0.5])
    assert report.bad_rate.tolist() == pytest.approx([0.5, 0.2, 0.1])
    assert report.points.tolist() == [500, 560, 600]


def test_score_bands_compare_prediction_with_outcome():
    score = pd.Series(np.repeat(np.arange(500, 600, 10), 10))
    is_bad = pd.Series(np.concatenate([np.arange(10) < 10 - i for i in range(10)]).astype(int))
    bands = bs.score_band_report(score, is_bad)
    assert bands.score_band.tolist() == list(range(1, 11))
    assert bands.lowest_score.tolist() == bands.highest_score.tolist() == list(range(500, 600, 10))
    assert bands.predicted_bad_rate.tolist() == pytest.approx(probability_of_bad(range(500, 600, 10)))
    assert bands.observed_bad_rate.tolist() == pytest.approx([1 - i / 10 for i in range(10)])


def test_time_check_never_fits_on_2013(monkeypatch):
    data = pd.DataFrame({
        "issue_year": [2011] * 10 + [2012] * 20 + [2013] * 40,
        "fico_low": [640, 720] * 35, "benchmark_int_rate": [20.0, 10.0] * 35,
        "is_bad": [1, 0] * 35})
    fitted_on = []

    def fake_build(frame, is_bad, candidates):
        fitted_on.append((sorted(frame.issue_year.unique()), len(is_bad)))
        return small_card()

    monkeypatch.setattr(bs, "build_scorecard", fake_build)
    _, table, bands = bs.development_check(data)
    assert fitted_on == [([2011, 2012], 30)]
    assert table.loans.tolist() == [30] * 3 + [40] * 3
    assert bands.loans.sum() == 40
    # Low scores, low FICO and high rates all mark the bad loans here, so each AUC is 1.
    assert table.auc.tolist() == [1.0] * 6
