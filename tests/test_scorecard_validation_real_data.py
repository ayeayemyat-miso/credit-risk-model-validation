"""Checks on the published validation results. The 2015 model run is not repeated here."""
from hashlib import sha256
import json

import pandas as pd
import pytest

import scorecard_validation as sv
from build_scorecard import MODEL
from challenger import GRID, SETTINGS_FILE
from sql_layer import DB

pytestmark = pytest.mark.skipif(not (DB.exists() and sv.POLICY.exists() and SETTINGS_FILE.exists()),
                                reason="run the scripts listed in the README first")


def published(sample, name):
    return pd.read_csv(sv.REPORT_DIR / sample / f"{name}.csv")


@pytest.fixture(scope="module")
def rerun():
    return sv.validate("validation")


def test_policy_belongs_to_the_frozen_scorecard():
    policy = json.loads(sv.POLICY.read_text(encoding="utf-8"))
    assert policy["scorecard_sha256"] == sha256(MODEL.read_bytes()).hexdigest()
    assert (policy["cutoff"], policy["yearly_cost"], policy["log_odds_shift"]) == (510, 0.07, 0)
    assert policy["chosen_on"] == "validation"


def test_2014_reports_are_reproducible(rerun):
    reports, policy = rerun
    assert policy == json.loads(sv.POLICY.read_text(encoding="utf-8"))
    for name, fresh in reports.items():
        pd.testing.assert_frame_equal(published("validation", name), fresh.reset_index(drop=True),
                                      check_dtype=False, rtol=1e-6)


# Re-derived with separate SQL and scikit-learn code: sample, loans, AUC, predicted / observed,
# declined loans, result of declined loans and of all loans at a 7% cost (USD million).
@pytest.mark.parametrize("sample, loans, auc, ratio, declined, declined_result, total_result", [
    ("validation", 162_570, 0.64426, 0.9292, 62_163, -8.5524, -3.9985),
    ("final_test", 194_357, 0.64497, 0.8323, 70_030, -28.3857, -58.6712)])
def test_headline_figures(sample, loans, auc, ratio, declined, declined_result, total_result):
    assert published(sample, "by_quarter").loans.sum() == loans
    assert published(sample, "models").auc[0] == pytest.approx(auc, abs=1e-5)
    assert published(sample, "limits").value[0] == pytest.approx(ratio, abs=1e-4)
    row = published(sample, "declined_loans").iloc[0]
    assert (row.cutoff, row.loans) == (510, declined)
    assert row["net_result_musd_cost_7%"] == pytest.approx(declined_result, abs=1e-4)
    assert published(sample, "cutoffs")["net_result_musd_cost_7%"][0] == pytest.approx(total_result, abs=1e-4)


def fingerprint(paths):
    text = "".join(path.name + path.read_text(encoding="utf-8") for path in sorted(paths))
    return sha256(text.encode()).hexdigest()


def test_final_test_reports_are_the_original_ones():
    """Any later change to a 2015 table, or to the record of the challenger settings, fails here."""
    assert fingerprint((sv.REPORT_DIR / "final_test").glob("*.csv")) == (
        "329b6deb686de99253a69e04192bb8d6c9e40ed8d75a800ccbb3c4cd85b2d6f5")
    assert fingerprint([sv.REPORT_DIR / "challenger_settings.csv"]) == (
        "5cb2f5feab2a24fef384260c630efc5156d80212471115fde9f55fb649b72284")


def test_published_limits():
    assert published("validation", "limits").result.tolist() == ["green"] * 5
    assert published("final_test", "limits").result.tolist() == ["amber", "red", "green", "green", "green"]


def test_published_model_comparison():
    for sample, aucs in (("validation", [0.6443, 0.6547, 0.5953, 0.6577]),
                         ("final_test", [0.6450, 0.6542, 0.6014, 0.6773])):
        table = published(sample, "models")
        assert table.auc.tolist() == pytest.approx(aucs, abs=6e-5)
        assert 0 < table.difference_low[1] < table.difference_high[1] < 0.02


def test_policy_of_another_scorecard_is_refused():
    policy = json.loads(sv.POLICY.read_text(encoding="utf-8")) | {"scorecard_sha256": "other"}
    with pytest.raises(RuntimeError, match="scorecard or the challenger changed"):
        sv.validate("validation", policy)


def test_all_settings_in_the_grid_were_compared():
    table = pd.read_csv(sv.REPORT_DIR / "challenger_settings.csv")
    names = list(GRID[0])
    assert sorted(table[names].itertuples(index=False, name=None)) == sorted(
        tuple(setting[name] for name in names) for setting in GRID)
    assert table[names].iloc[0].to_dict() == json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
