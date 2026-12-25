"""Validation measures and cut-off rules checked on small made-up data. No download needed."""
import json
from math import log
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import challenger
import scorecard_validation as sv
from challenger import CATEGORICAL, NUMERIC, Challenger
from scorecard import Characteristic, Scorecard, probability_of_bad


def simulated(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    first = rng.normal(size=n)
    second = 0.6 * first + rng.normal(size=n)
    is_bad = (rng.random(n) < 1 / (1 + np.exp(2 - first))).astype(int)
    return is_bad, first, second


# ---- Ranking power ----

def test_auc_matches_scikit_learn_also_with_ties():
    is_bad, first, second = simulated()
    aucs, _ = sv.auc_with_covariance(is_bad, [first, np.round(second)])
    assert aucs == pytest.approx([roc_auc_score(is_bad, first), roc_auc_score(is_bad, np.round(second))])


def test_auc_errors_match_a_bootstrap():
    is_bad, first, second = simulated()
    _, covariance = sv.auc_with_covariance(is_bad, [first, second])
    rng = np.random.default_rng(2)
    draws = []
    for _ in range(1000):
        i = rng.integers(0, len(is_bad), len(is_bad))
        draws.append(sv.auc_with_covariance(is_bad[i], [first[i], second[i]])[0])
    simulated_covariance = np.cov(np.array(draws).T)
    assert np.sqrt(np.diag(covariance)) == pytest.approx(np.sqrt(np.diag(simulated_covariance)), rel=0.1)
    assert covariance[0, 1] == pytest.approx(simulated_covariance[0, 1], rel=0.25)


def test_model_comparison_measures_the_gap_from_the_first_model():
    is_bad, first, second = simulated()
    table = sv.compare_models(is_bad, {"scorecard": second, "challenger": first})
    assert table.auc_minus_scorecard[0] == table.difference_low[0] == table.difference_high[0] == 0
    gap = roc_auc_score(is_bad, first) - roc_auc_score(is_bad, second)
    assert table.auc_minus_scorecard[1] == pytest.approx(gap)
    assert 0 < table.difference_low[1] < gap < table.difference_high[1]


# ---- Stability ----

def test_psi_by_hand():
    # Shares 0.5/0.5 against 0.8/0.2; the added 0.5 per group is negligible here.
    assert sv.psi([500000, 500000], [800000, 200000]) == pytest.approx(
        0.3 * log(1.6) - 0.3 * log(0.4), abs=1e-5)
    assert sv.psi([10, 20], [100, 200]) == pytest.approx(0, abs=1e-3)


def test_score_psi_uses_development_bands():
    development = np.arange(1000)
    assert sv.score_psi(development, development) == 0
    assert sv.score_psi(development, development + 300) > 0.25


# ---- Calibration ----

def test_recalibration_reaches_the_observed_rate_and_keeps_the_order():
    probability = np.linspace(0.02, 0.4, 200)
    is_bad = np.arange(200) < 60
    shift = sv.recalibration_shift(probability, is_bad)
    moved = sv.shifted(probability, shift)
    assert moved.mean() == pytest.approx(0.3) and (np.diff(moved) > 0).all()
    assert sv.shifted(0.2, log(2)) == pytest.approx(1 / 3)          # odds 1:4 become 2:4


def test_groups_report_calibration_and_skip_small_ones():
    frame = pd.DataFrame({"g": ["a"] * 100 + ["b"] * 10, "is_bad": [1, 0] * 55,
                          "probability": 0.25, "score": [500, 600] * 55})
    table = sv.by_group(frame, frame.g, minimum=50)
    assert table.group.tolist() == ["a"] and table.predicted_over_observed[0] == 0.5
    assert table.auc[0] == 1 and table.flag[0]


@pytest.mark.parametrize("probability, good_above, flag", [
    (0.50, 100, False), (0.59, 100, False), (0.61, 100, True), (0.39, 100, True),
    (0.50, 20, False), (0.50, 10, True)])
def test_group_flags_follow_the_written_limits(probability, good_above, flag):
    # Of 100 good loans, `good_above` score above all 100 bad loans and the rest tie with them,
    # so the AUC is 0.5 + good_above / 200.
    frame = pd.DataFrame({"g": "a", "is_bad": [1] * 100 + [0] * 100, "probability": probability,
                          "score": [500] * 100 + [600] * good_above + [500] * (100 - good_above)})
    assert sv.by_group(frame, frame.g, minimum=50).flag[0] == flag


# ---- Limits ----

def limits(ratio, band_ratios, fall, observed=None, stability=0.0):
    observed = observed or np.linspace(0.30, 0.05, len(band_ratios))
    data = pd.DataFrame({"probability": [0.2 * ratio] * 10, "is_bad": [1, 1] + [0] * 8})
    bands = pd.DataFrame({"observed_bad_rate": observed,
                          "predicted_bad_rate": np.array(observed) * band_ratios})
    return sv.check_limits(data, bands, 0.65, 0.65 - fall, stability).result.tolist()


def test_limits_follow_the_written_rules():
    fine = [1.0] * 10
    assert limits(1.0, fine, 0.0) == ["green"] * 5
    assert [limits(r, fine, 0)[0] for r in (0.90, 0.89, 1.11, 0.81, 0.79, 1.21)] == [
        "green", "amber", "amber", "amber", "red", "red"]
    assert limits(1, [0.7, 1.3] + [1.0] * 8, 0)[1] == "amber"
    assert limits(1, [0.7, 1.3, 1.3] + [1.0] * 7, 0)[1] == "red"
    assert [limits(1, fine, f)[2] for f in (0.029, 0.031, 0.051)] == ["green", "amber", "red"]
    assert limits(1, [1.0] * 4, 0, [0.3, 0.1, 0.2, 0.05])[3] == "amber"
    assert limits(1, [1.0] * 5, 0, [0.3, 0.1, 0.2, 0.05, 0.06])[3] == "red"
    assert [limits(1, fine, 0, stability=p)[4] for p in (0.09, 0.11, 0.26)] == ["green", "amber", "red"]


# ---- Cut-off ----

LOANS = pd.DataFrame({
    "score": [450, 495, 520, 560], "is_bad": [1, 0, 1, 0], "probability": [0.3, 0.2, 0.1, 0.05],
    "funded_amnt": [1000.0] * 4, "benchmark_int_rate": [20.0, 10.0, 10.0, 10.0],
    "interest_received": [100.0, 150.0, 50.0, 150.0], "net_principal_loss": [600.0, 0.0, 200.0, 0.0]})


def test_net_result_by_hand():
    # First loan: 100 interest at 20% is a balance of 500 for one year, costing 35 at 7%.
    assert sv.net_result(LOANS, 0.07).tolist() == pytest.approx([100 - 600 - 35, 150 - 105,
                                                                 50 - 200 - 35, 150 - 105])


def test_cutoff_table_by_hand():
    table = sv.cutoff_table(LOANS, loss_given_bad=0.5).set_index("cutoff")
    row = table.loc[490]
    assert row.approval_rate == 0.75 and row.bad_rate_approved == pytest.approx(1 / 3)
    assert row.bad_loans_avoided == 0.5 and row.good_loans_declined == 0
    assert row.expected_loss_rate == pytest.approx((0.2 + 0.1 + 0.05) * 0.5 / 3)
    assert row.actual_loss_rate == pytest.approx(200 / 3000)
    assert row["net_result_musd_cost_7%"] == pytest.approx((45 - 185 + 45) / 1e6)
    # Declining the loss-making loan at 520 also loses the good one at 495.
    assert sv.choose_cutoff(table.reset_index()) == 530
    assert table.index.max() == 560


# ---- Scorecard reports ----

def two_variable_card():
    settings = dict(kind="numeric", categories=[], has_missing_bin=False, loans=[50, 50], bad=[10, 5],
                    woe=[-1.0, 1.0], iv=0.1, points=[200, 300], average_points=250.0)
    return Scorecard([Characteristic(name=n, label=n, reason=n, limits=[1.0], **settings)
                      for n in ("a", "b")], 0.0, [])


def test_input_shift_and_importance():
    card = two_variable_card()
    before = pd.DataFrame({"a": [0, 2] * 50, "b": [0, 2] * 50})
    after = pd.DataFrame({"a": [0, 2] * 50, "b": [0] * 90 + [2] * 10})
    table = sv.input_shift(card, before, after).set_index("variable")
    assert table.psi["a"] == 0 and table.psi["b"] > 0.25
    assert table.average_points_now.tolist() == [250, 210]

    # Only a separates bad from good, so ignoring it costs the ranking and ignoring b does not.
    data = pd.DataFrame({"a": [0] * 50 + [2] * 50, "b": [0, 2] * 50, "is_bad": [1] * 50 + [0] * 50})
    lost = sv.variable_importance(card, data).set_index("variable").auc_lost
    assert lost["a"] > 0.3 and lost["b"] <= 0


# ---- Final test guard ----

def test_final_test_needs_a_saved_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "POLICY", tmp_path / "policy.json")
    with pytest.raises(RuntimeError, match="Save the cut-off"):
        sv.load_sample("final_test")
    with pytest.raises(SystemExit):
        sv.main(final_test=True)


# ---- Challenger ----

def test_challenger_only_moves_risk_in_the_expected_direction():
    rng = np.random.default_rng(4)
    n = 6000
    data = pd.DataFrame({name: rng.uniform(0, 10, n) for name in NUMERIC}
                        | {name: rng.choice(["x", "y"], n) for name in CATEGORICAL})
    # Here high FICO is made risky, against the direction set in advance.
    is_bad = (rng.random(n) < 0.1 + 0.03 * data.fico_low + 0.03 * data.dti_combined).astype(int)
    model = Challenger(max_leaf_nodes=8, max_iter=30, learning_rate=0.1).fit(data, is_bad)
    grid = pd.concat([data.head(1)] * 11, ignore_index=True)
    steps = np.arange(0, 11.0)
    assert np.ptp(model.probability_of_bad(grid.assign(fico_low=steps))) == pytest.approx(0)
    by_dti = model.probability_of_bad(grid.assign(dti_combined=steps))
    assert (np.diff(by_dti) >= 0).all() and by_dti[-1] > by_dti[0] + 0.1
    # An unseen category and a missing value are accepted.
    assert np.isfinite(model.probability_of_bad(grid.assign(purpose="new", fico_low=np.nan))).all()


def test_challenger_settings_are_chosen_on_2013(monkeypatch):
    """The setting that ranks 2013 best comes first, even if another fits 2011-2012 better."""
    class Fake:
        def __init__(self, use):
            self.use = use

        def fit(self, data, is_bad):
            assert data.issue_year.max() == 2012
            return self

        def probability_of_bad(self, data):
            return data[self.use]

    monkeypatch.setattr(challenger, "Challenger", Fake)
    monkeypatch.setattr(challenger, "GRID", [{"use": "good_early"}, {"use": "good_late"}])
    data = pd.DataFrame({"issue_year": [2011, 2012, 2013, 2013], "is_bad": [1, 0, 1, 0],
                         "good_early": [1, 0, 0, 1], "good_late": [0, 1, 1, 0]})
    table = challenger.choose_settings(data)
    assert table.use.tolist() == ["good_late", "good_early"] and table.auc_2013.tolist() == [1, 0]


def test_unknown_category_is_treated_as_missing():
    rng = np.random.default_rng(6)
    n = 6000
    data = pd.DataFrame({name: rng.uniform(0, 10, n) for name in NUMERIC}
                        | {name: rng.choice(["x", "y"], n) for name in CATEGORICAL})
    is_bad = (rng.random(n) < np.where(data.purpose == "x", 0.6, 0.1)).astype(int)
    model = Challenger(max_leaf_nodes=8, max_iter=30, learning_rate=0.1).fit(data, is_bad)
    assert model._inputs(data.head(5).assign(purpose="new")).purpose.isna().all()
    x, y = (model.probability_of_bad(data.head(1).assign(purpose=p))[0] for p in "xy")
    assert x > y + 0.2


def test_challenger_script_saves_the_best_setting(tmp_path, monkeypatch):
    table = pd.DataFrame([{"max_leaf_nodes": 8, "max_iter": 150, "learning_rate": 0.08, "auc_2013": 0.65},
                          {"max_leaf_nodes": 4, "max_iter": 600, "learning_rate": 0.03, "auc_2013": 0.64}])
    monkeypatch.setattr(challenger, "SETTINGS_FILE", tmp_path / "challenger.json")
    monkeypatch.setattr(challenger, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(challenger, "load_development", lambda: pd.DataFrame({"is_bad": [0, 1]}))
    monkeypatch.setattr(challenger, "choose_settings", lambda data: table)
    monkeypatch.setattr(challenger, "fit_challenger",
                        lambda data: SimpleNamespace(probability_of_bad=lambda d: [0.1, 0.2]))
    challenger.main()
    assert json.loads((tmp_path / "challenger.json").read_text()) == {
        "max_leaf_nodes": 8, "max_iter": 150, "learning_rate": 0.08}


# ---- Cost range ----

def test_holding_cost_applies_to_bad_loans_only():
    loans = LOANS.assign(principal_received=[400.0, 1000.0, 700.0, 1000.0])
    extra = sv.net_result(loans, 0.06) - sv.net_result(loans, 0.06, holding_months=6)
    assert extra.tolist() == pytest.approx([600 * 0.06 / 2, 0, 300 * 0.06 / 2, 0])


def test_cutoff_by_cost_marks_choices_at_the_edge():
    # At this cost level every loan at every score loses money, so the rule runs to the edge.
    n = 400
    loans = pd.DataFrame({"score": np.linspace(400, 640, n), "is_bad": 0, "funded_amnt": 1000.0,
                          "principal_received": 1000.0, "benchmark_int_rate": 7.0,
                          "interest_received": 70.0, "net_principal_loss": 0.0})
    table = sv.cutoff_by_cost(loans)
    first = table[table.months_held_after_last_payment == 0].set_index("yearly_cost")
    assert first.cutoff[0.05] == 400 and first.cutoff[0.08] == 600
    assert first.net_result_musd_all_loans[0.05] == pytest.approx(n * 20 / 1e6)
    loans.loc[0, "is_bad"] = 1
    edges = sv.cutoff_table(loans.assign(probability=0.1), 0.5)
    with pytest.warns(UserWarning, match="edge of the range"):
        sv.choose_cutoff(edges, 0.05)


# ---- Whole run on made-up loans: 2014 choices, then the final test ----

def made_up_loans(sample):
    rng = np.random.default_rng({"development": 1, "validation": 2, "final_test": 3}[sample])
    n = 9000
    data = pd.DataFrame({
        "fico_low": rng.choice([660.0, 760.0], n), "dti_combined": rng.choice([10.0, 30.0], n),
        "annual_inc_combined": rng.uniform(20000, 120000, n), "loan_amnt": 10000.0, "revol_util": 50.0,
        "inq_last_6mths": 0.0, "purpose": "car", "home_ownership": "RENT",
        "benchmark_int_rate": rng.uniform(6, 20, n), "funded_amnt": 10000.0,
        "issue_month": pd.Timestamp("2014-02-01")})
    # More loans go bad than the card predicts: the overall check should be amber.
    probability = probability_of_bad(small_card().score(data))
    data["is_bad"] = (rng.random(n) < probability * 1.19).astype(int)
    data["principal_received"] = np.where(data.is_bad == 1, 4000.0, 10000.0)
    data["net_principal_loss"] = 10000 - data.principal_received
    data["interest_received"] = 1800.0
    return sv.add_derived(data)


def small_card():
    settings = dict(kind="numeric", categories=[], has_missing_bin=False, loans=[50, 50], bad=[10, 5],
                    iv=0.1, average_points=270.0)
    return Scorecard([
        Characteristic(name="fico_low", label="f", reason="f", limits=[700.0], woe=[-1.0, 1.0],
                       points=[240, 300], **settings),
        Characteristic(name="dti_combined", label="d", reason="d", limits=[20.0], woe=[1.0, -1.0],
                       points=[290, 240], **settings)], 0.0, [])


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "scorecard.json").write_text("card")
    (tmp_path / "challenger.json").write_text('{"max_iter": 1}')
    for name, value in {
            "MODEL": tmp_path / "scorecard.json", "SETTINGS_FILE": tmp_path / "challenger.json",
            "POLICY": tmp_path / "policy.json", "REPORT_DIR": tmp_path / "reports",
            "load_sample": made_up_loans, "Scorecard": SimpleNamespace(load=lambda path: small_card()),
            "fit_challenger": lambda data: SimpleNamespace(
                probability_of_bad=lambda d: d.fico_low.rsub(1000).to_numpy() / 5000)}.items():
        monkeypatch.setattr(sv, name, value)
    return tmp_path


def read(project, sample, name):
    return pd.read_csv(project / "reports" / sample / f"{name}.csv")


def test_final_run_uses_the_saved_choices_and_changes_nothing(project):
    sv.main()
    policy = json.loads(sv.POLICY.read_text())
    data = made_up_loans("validation")
    predicted = probability_of_bad(small_card().score(data))
    assert read(project, "validation", "limits").result[0] == "amber"      # so it recalibrates
    assert policy["log_odds_shift"] == pytest.approx(sv.recalibration_shift(predicted, data.is_bad))
    before = {p: p.read_bytes() for p in project.rglob("*.*") if p.is_file()}

    # A saved cut-off the rule would not pick shows whether the final run really uses it.
    policy["cutoff"] = 535
    sv.POLICY.write_text(json.dumps(policy))
    before[sv.POLICY] = sv.POLICY.read_bytes()
    sv.main(final_test=True)
    assert all(path.read_bytes() == content for path, content in before.items())

    data = made_up_loans("final_test")
    score = small_card().score(data)
    old = probability_of_bad(score)
    new = sv.shifted(old, policy["log_odds_shift"])
    declined = read(project, "final_test", "declined_loans").iloc[0]
    assert (declined.cutoff, declined.loans) == (535, (score < 535).sum())
    assert read(project, "final_test", "limits").value[0] == pytest.approx(old.mean() / data.is_bad.mean())
    assert read(project, "final_test", "limits_recalibrated").value[0] == pytest.approx(
        new.mean() / data.is_bad.mean())
    bands = read(project, "final_test", "score_bands_recalibrated")
    assert np.average(bands.predicted_bad_rate, weights=bands.loans) == pytest.approx(new.mean())
    unchanged = read(project, "final_test", "sensitivity").iloc[0]
    assert unchanged.predicted_bad_rate == pytest.approx(new.mean())
    assert unchanged.approval_rate == pytest.approx((score >= 535).mean())


def test_saved_choices_are_protected(project):
    sv.main()
    sv.main()                                                    # the same result is fine
    saved = json.loads(sv.POLICY.read_text())
    sv.POLICY.write_text(json.dumps(saved | {"cutoff": 420}))
    with pytest.raises(SystemExit, match="never replaced"):
        sv.main()
    assert json.loads(sv.POLICY.read_text())["cutoff"] == 420
    sv.SETTINGS_FILE.write_text('{"max_iter": 2}')
    with pytest.raises(RuntimeError, match="challenger changed"):
        sv.main(final_test=True)
    sv.SETTINGS_FILE.unlink()
    with pytest.raises(SystemExit, match="challenger settings first"):
        sv.main()
