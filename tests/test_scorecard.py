"""Scorecard maths checked against hand calculations and against scikit-learn."""
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import scorecard as sc
from scorecard import Candidate, Characteristic, Scorecard

FICO = Candidate("fico", "FICO", "low", "FICO is low")


def characteristic(name="x", woe=(-1.0, 1.0), points=(10, 50), average=30.0, **changes):
    settings = dict(name=name, label=name, reason=f"{name} reason", kind="numeric", limits=[100.0],
                    categories=[], has_missing_bin=False, loans=[50, 50], bad=[10, 5],
                    woe=list(woe), iv=0.1, points=list(points), average_points=average)
    return Characteristic(**(settings | changes))


def grouped(rates, size=1000):
    """One value 0, 1, 2 ... per group, each with an exact bad rate."""
    x = np.repeat(np.arange(len(rates)), size)
    bad = np.concatenate([np.arange(size) < round(rate * size) for rate in rates]).astype(int)
    return x, bad


# ---- WOE and IV ----

def test_woe_and_iv_by_hand():
    # Good 90 and 60, bad 10 and 40, each plus 0.5.
    woe, iv = sc.woe_and_iv([100, 100], [10, 40])
    good, bad = (90.5 / 151, 60.5 / 151), (10.5 / 51, 40.5 / 51)
    assert woe == pytest.approx([log(good[0] / bad[0]), log(good[1] / bad[1])])
    assert iv == pytest.approx((good[0] - bad[0]) * woe[0] + (good[1] - bad[1]) * woe[1])
    assert woe[0] > 0 > woe[1]


def test_woe_is_finite_when_a_bin_has_no_bad_loans():
    woe, _ = sc.woe_and_iv([100, 100], [0, 20])
    assert np.isfinite(woe).all()


def test_difference_z_by_hand():
    # Rates 0.1 and 0.2, pooled 0.15, error sqrt(0.15 * 0.85 * 2 / 100).
    assert sc.difference_z([100, 100], [10, 20], 0) == pytest.approx(0.1 / (0.15 * 0.85 * 0.02) ** 0.5)


# ---- Binning ----

def test_bins_are_monotonic_and_keep_real_differences():
    x, bad = grouped([0.30, 0.20, 0.22, 0.10])
    c = sc.bin_candidate(FICO, x, bad)
    # 1 and 2 move the wrong way, so they are joined.
    assert c.limits == [1.0, 3.0]
    assert (c.loans, c.bad) == ([1000, 2000, 1000], [300, 420, 100])
    assert c.woe == sorted(c.woe)


def test_direction_is_never_reversed_to_fit_the_data():
    x, bad = grouped([0.10, 0.20, 0.30])
    c = sc.bin_candidate(FICO, x, bad)          # low values should be risky, but are not
    assert c.limits == [] and c.iv == pytest.approx(0)


def test_similar_neighbours_are_merged():
    x, bad = grouped([0.30, 0.295, 0.10])
    assert sc.bin_candidate(FICO, x, bad).limits == [2.0]


def test_small_bins_are_merged():
    x = np.repeat([0, 1, 2], [1000, 60, 1000])  # the middle value holds 2.9%
    bad = np.concatenate([np.arange(1000) < 400, np.arange(60) < 12, np.arange(1000) < 50]).astype(int)
    c = sc.bin_candidate(FICO, x, bad)
    assert min(c.loans) >= sc.MIN_BIN_SHARE * len(x)
    assert sum(c.loans) == 2060 and sum(c.bad) == 462


def test_at_most_six_bins():
    x, bad = grouped([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    assert len(sc.bin_candidate(FICO, x, bad).loans) == 6


def test_missing_values_get_their_own_bin_when_common():
    x, bad = grouped([0.30, 0.10])
    c = sc.bin_candidate(FICO, np.append(x.astype(float), [np.nan] * 100), np.append(bad, [1] * 100))
    assert c.has_missing_bin and (c.loans[-1], c.bad[-1]) == (100, 100)
    assert list(c.bin_index([np.nan, 0, 1])) == [2, 0, 1]


def test_rare_missing_and_unseen_values_take_the_riskiest_bin():
    x, bad = grouped([0.10, 0.30])
    c = sc.bin_candidate(Candidate("d", "d", "high", ""), x, bad)
    assert not c.has_missing_bin
    assert list(c.bin_index([np.nan])) == [1]
    low_is_risky = sc.bin_candidate(FICO, x, bad[::-1])
    assert list(low_is_risky.bin_index([np.nan, 1])) == [0, 1]
    names = np.array(["own", "rent"])[x]
    c = sc.bin_candidate(Candidate("h", "h", "category", ""), names, bad)
    assert c.categories == [["own"], ["rent"]]
    assert list(c.bin_index(["own", "rent", "castle", None])) == [0, 1, 1, 1]


def test_rare_categories_are_pooled():
    names = ["a"] * 1000 + ["b"] * 1000 + ["c"] * 5 + ["d"] * 5
    bad = ([1] * 100 + [0] * 900) + ([1] * 300 + [0] * 700) + [1] * 5 + [0] * 5
    c = sc.bin_candidate(Candidate("h", "h", "category", ""), names, bad)
    assert sorted(name for group in c.categories for name in group) == ["a", "b", "c", "d"]
    assert any({"c", "d"} <= set(group) for group in c.categories)


def test_lower_limit_belongs_to_the_bin():
    c = characteristic()
    assert list(c.bin_index([99.99, 100, 101])) == [0, 1, 1]
    assert c.bin_labels() == ["below 100", "100 or more"]


# ---- Regression ----

def test_logistic_matches_scikit_learn():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5000, 3))
    y = rng.random(5000) < 1 / (1 + np.exp(1.5 - x @ [0.8, -0.5, 0.0]))
    beta, p = sc.fit_logistic(x, y.astype(int))
    reference = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(x, y)
    assert beta == pytest.approx(np.append(reference.intercept_, reference.coef_), abs=1e-5)
    assert p[1] < 1e-6 and p[2] < 1e-6 and p[3] > 0.01


def test_logistic_p_value_by_hand():
    # One yes/no variable: the coefficient is the log odds ratio and its error is
    # sqrt(1/a + 1/b + 1/c + 1/d) for the four counts.
    x = np.repeat([0, 0, 1, 1], [80, 20, 65, 35])[:, None]
    y = np.repeat([0, 1, 0, 1], [80, 20, 65, 35])
    beta, p = sc.fit_logistic(x, y)
    from scipy.stats import norm
    odds = log((35 / 65) / (20 / 80))
    assert beta == pytest.approx([log(20 / 80), odds])
    assert p[1] == pytest.approx(2 * norm.sf(odds / (1/80 + 1/20 + 1/65 + 1/35) ** 0.5))


# ---- Points ----

def test_points_scale():
    assert sc.probability_of_bad(600) == pytest.approx(1 / 31)
    assert sc.probability_of_bad(640) == pytest.approx(1 / 61)     # odds double every 40 points
    assert sc.probability_of_bad(560) == pytest.approx(1 / 16)


def test_points_reproduce_the_regression_probability():
    first, second = characteristic("a", woe=(-0.8, 0.6)), characteristic("b", woe=(-0.3, 0.4))
    first.coefficient, second.coefficient = -0.9, -1.1
    sc.assign_points([first, second], intercept=-2.0)
    for i in (0, 1):
        for j in (0, 1):
            logit = -2.0 - 0.9 * first.woe[i] - 1.1 * second.woe[j]
            score = first.points[i] + second.points[j]
            exact = 600 - 40 / log(2) * (logit + log(30))
            assert score == pytest.approx(exact, abs=1)             # at most 0.5 rounding each
    assert first.average_points == pytest.approx(sum(first.points) / 2)


def test_average_points_are_weighted_by_loans():
    c = characteristic(loans=[90, 10])
    c.coefficient = -1.0
    sc.assign_points([c], intercept=-2.0)
    assert c.average_points == pytest.approx(0.9 * c.points[0] + 0.1 * c.points[1])


# ---- Reasons ----

def test_reasons_are_ordered_by_points_lost_against_the_average():
    card = Scorecard([
        characteristic("a", points=(25, 50), average=30),    # loses 5
        characteristic("b", points=(5, 50), average=30),     # loses 25
        characteristic("c", points=(28, 90), average=30),    # loses 2: too little to mention
        characteristic("d", points=(10, 50), average=30),    # loses 20
        characteristic("e", points=(27, 50), average=30),    # loses 3
    ], 0.0, [])
    weak = pd.DataFrame([dict.fromkeys("abcde", 0), dict.fromkeys("abcde", 200)], index=[7, 9])
    reasons = card.reasons(weak)
    assert reasons[7] == ["b reason", "d reason", "a reason", "e reason"]
    assert reasons[9] == []                                  # above average everywhere
    assert card.score(weak).to_dict() == {7: 95, 9: 290}


def test_reason_limits():
    """At most four reasons, and none for a shortfall under three points."""
    weak = pd.DataFrame([dict.fromkeys("abcde", 0)])
    five = Scorecard([characteristic(n, points=(10, 50), average=30) for n in "abcde"], 0.0, [])
    assert five.reasons(weak)[0] == ["a reason", "b reason", "c reason", "d reason"]
    small = Scorecard([characteristic("a", points=(27, 50), average=30),
                       characteristic("b", points=(28, 50), average=30)], 0.0, [])
    assert small.reasons(weak)[0] == ["a reason"]


def test_unknown_values_are_named_as_unknown():
    """A missing or unseen value must not be described as if it had been observed."""
    card = Scorecard([
        characteristic("n"),
        characteristic("h", kind="category", limits=[], categories=[["rent"], ["own"]]),
    ], 0.0, [])
    frame = pd.DataFrame({"n": [np.nan, 5], "h": ["castle", "rent"]})
    assert card.reasons(frame).tolist() == [
        ["n: missing or not recognised", "h: missing or not recognised"], ["n reason", "h reason"]]
    assert card.score(frame).tolist() == [20, 20]            # both take the riskiest bin


@pytest.mark.parametrize("value", [-1, np.inf, -np.inf])
def test_impossible_numbers_are_refused(value):
    with pytest.raises(ValueError, match="not possible"):
        characteristic().bin_index([150, value])


# ---- Whole build ----

@pytest.fixture(scope="module")
def built():
    rng = np.random.default_rng(3)
    n = 20000
    data = pd.DataFrame({"strong": rng.integers(0, 5, n), "medium": rng.integers(0, 4, n),
                         "noise": rng.integers(0, 5, n)})
    data["copy"] = np.where(rng.random(n) < 0.9, data.strong, rng.integers(0, 5, n))
    logit = -3 + 0.5 * data.strong + 0.4 * data.medium
    is_bad = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    candidates = [Candidate(name, name, "high", f"{name} reason")
                  for name in ("copy", "noise", "medium", "strong")]
    return data, is_bad, sc.build_scorecard(data, is_bad, candidates)


def test_build_keeps_real_variables_and_explains_the_rest(built):
    _, _, card = built
    decision = {row["variable"]: row["decision"] for row in card.selection}
    assert decision["strong"] == decision["medium"] == "used"
    assert decision["copy"] == "dropped: too similar to strong"
    assert decision["noise"].startswith("dropped: information value")
    assert [c.name for c in card.characteristics] == ["strong", "medium"]


def test_built_score_is_calibrated_and_safer_bins_earn_more(built):
    data, is_bad, card = built
    assert sc.probability_of_bad(card.score(data)).mean() == pytest.approx(is_bad.mean(), abs=0.003)
    for c in card.characteristics:
        assert np.array_equal(np.argsort(c.points), np.argsort(c.woe))


def test_wrong_sign_and_insignificant_variables_are_removed(monkeypatch):
    rng = np.random.default_rng(5)
    n = 30000
    a = rng.integers(0, 4, n)
    # b looks risky alone only because it moves with a; its own effect is protective.
    b = np.clip(a + rng.integers(-2, 3, n), 0, 5)
    is_bad = (rng.random(n) < 1 / (1 + np.exp(3 - 1.0 * a + 0.15 * b))).astype(int)
    monkeypatch.setattr(sc, "MAX_CORRELATION", 0.99)
    card = sc.build_scorecard(pd.DataFrame({"a": a, "b": b}), is_bad,
                              [Candidate("a", "a", "high", ""), Candidate("b", "b", "high", "")])
    decision = {row["variable"]: row["decision"] for row in card.selection}
    assert decision == {"a": "used", "b": "dropped: wrong sign next to the other variables"}

    # c mostly repeats a, so its own small effect is far from the strict limit set here.
    c = np.where(rng.random(n) < 0.5, a, rng.integers(0, 4, n))
    is_bad = (rng.random(n) < 1 / (1 + np.exp(3 - 1.0 * a - 0.08 * c))).astype(int)
    monkeypatch.setattr(sc, "MAX_P_VALUE", 1e-12)
    card = sc.build_scorecard(pd.DataFrame({"a": a, "c": c}), is_bad,
                              [Candidate("a", "a", "high", ""), Candidate("c", "c", "high", "")])
    decision = {row["variable"]: row["decision"] for row in card.selection}
    assert decision == {"a": "used", "c": "dropped: not significant next to the other variables"}


def test_strong_negative_correlation_also_counts_as_too_similar():
    rng = np.random.default_rng(7)
    a, noise = rng.normal(size=(2, 30000))
    b = -0.85 * a + (1 - 0.85 ** 2) ** 0.5 * noise
    is_bad = (rng.random(30000) < 1 / (1 + np.exp(2 - 3 * a - 3 * b))).astype(int)
    card = sc.build_scorecard(pd.DataFrame({"a": a + 10, "b": b + 10}), is_bad,
                              [Candidate("a", "a", "high", ""), Candidate("b", "b", "high", "")])
    assert sorted(row["decision"][:20] for row in card.selection) == ["dropped: too similar", "used"]


def test_saved_scorecard_gives_the_same_scores(built, tmp_path, monkeypatch):
    data, _, card = built
    path = tmp_path / "card.json"
    card.save(path)
    loaded = Scorecard.load(path)
    assert loaded.score(data).equals(card.score(data))
    assert loaded.reasons(data.head(50)).equals(card.reasons(data.head(50)))
    for name in ("BASE_SCORE", "BASE_ODDS", "PDO"):
        with monkeypatch.context() as changed:
            changed.setattr(sc, name, 20)
            with pytest.raises(ValueError, match="points scale"):
                Scorecard.load(path)


def test_saving_the_published_scorecard_gives_the_same_bytes(tmp_path):
    published = Path(__file__).resolve().parents[1] / "models" / "scorecard.json"
    copy = tmp_path / "scorecard.json"
    Scorecard.load(published).save(copy)
    assert copy.read_bytes() == published.read_bytes()
