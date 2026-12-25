"""Expected credit loss checked by hand on simple cases."""
import numpy as np
import pandas as pd
import pytest

import ecl_illustration as ecl
from sql_layer import DB, ROOT

MONTHS = np.arange(37)
NONE_EARLY = (MONTHS == 36).astype(float)          # every good loan runs to month 36
EVEN = (np.full(36, 1 / 36), NONE_EARLY)
AT_ONCE = (np.eye(36)[0], NONE_EARLY)              # every bad loan stops right after month 0


def test_loss_by_hand_without_interest():
    # 3,600 at 0%: the balance falls by 100 a month. 36% chance of default, 1% a month.
    result = ecl.expected_credit_loss(3600, 0, 0.36, 0, EVEN, loss_given_default=0.5)
    assert result["stage"] == 1
    # Default within 12 months means the last payment was number 0 to 8.
    assert result["chance_12_months"] == pytest.approx(0.09)
    assert result["loss_12_months"] == pytest.approx(0.01 * 0.5 * sum(range(2800, 3601, 100)))
    assert result["loss_lifetime"] == pytest.approx(0.01 * 0.5 * sum(range(100, 3601, 100)))
    assert result["expected_credit_loss"] == result["loss_12_months"]
    by_month = result["by_month"]
    assert by_month.expected_loss.iloc[0] == pytest.approx(0.01 * 0.5 * 3600)
    assert by_month.months_ahead.tolist() == list(range(4, 40))


def test_remaining_risk_counts_only_loans_still_open():
    result = ecl.expected_credit_loss(3600, 0, 0.36, 18, EVEN)
    assert result["balance"] == pytest.approx(1800)
    assert result["chance_lifetime"] == pytest.approx(0.18 / (1 - 0.18))
    # Half of the good loans are repaid in month 18, so they are no longer open after it.
    half = (EVEN[0], 0.5 * (MONTHS == 18) + 0.5 * NONE_EARLY)
    assert ecl.expected_credit_loss(3600, 0, 0.36, 18, half)["chance_lifetime"] \
        == pytest.approx(0.18 / (0.18 + 0.32))
    assert ecl.expected_credit_loss(3600, 0, 0.36, 17, half)["chance_lifetime"] \
        == pytest.approx(0.19 / (0.19 + 0.64))


def test_discounting_uses_the_month_of_default():
    result = ecl.expected_credit_loss(1000, 12, 0.2, 0, AT_ONCE, loss_given_default=1)
    assert result["loss_lifetime"] == pytest.approx(0.2 * 1000 / 1.01 ** 4)


def test_late_loan_uses_the_assumed_chance():
    def run(days, **change):
        return ecl.expected_credit_loss(3600, 12, 0.36, 18, EVEN, days, **change)
    late = run(60, late_default_chance=0.4, loss_given_default=1)
    assert late["stage"] == 2 and late["late"]
    assert late["expected_credit_loss"] == pytest.approx(0.4 * late["balance"] / 1.01)   # one month away
    assert run(30)["chance_lifetime"] == run(0)["chance_lifetime"] and not run(30)["late"]
    assert run(31)["chance_lifetime"] == run(89)["chance_lifetime"] == ecl.LATE_DEFAULT_CHANCE == 0.5
    # A lower assumption never makes a late loan safer than one paid on time.
    assert run(60, late_default_chance=0)["chance_lifetime"] == pytest.approx(run(0)["chance_lifetime"])


@pytest.mark.parametrize("days, ratio, expected", [
    (0, 1, 1), (30, 1.99, 1), (31, 1, 2), (0, 2, 2), (89, 1, 2), (90, 1, 3)])
def test_stages(days, ratio, expected):
    assert ecl.stage(days, ratio) == expected


def test_stage_decides_which_loss_is_used():
    def run(**change):
        return ecl.expected_credit_loss(10000, 12, 0.15, 6, EVEN, **change)
    assert run(risk_ratio=2)["expected_credit_loss"] == run(risk_ratio=2)["loss_lifetime"]
    default = run(days_past_due=90)
    assert default["expected_credit_loss"] == pytest.approx(default["balance"] * 0.895)
    assert run()["loss_12_months"] < run()["loss_lifetime"] < default["expected_credit_loss"]
    assert run(risk_ratio=2)["loss_lifetime"] == pytest.approx(2 * run()["loss_lifetime"])
    capped = run(risk_ratio=1000)
    assert capped["chance_lifetime"] == pytest.approx(1) and capped["capped"] and not run()["capped"]


def test_schedule_ends_at_zero():
    schedule = ecl.balances(10000, 14)
    assert schedule[0] == 10000 and schedule[-1] == pytest.approx(0, abs=1e-6) and len(schedule) == 37


def published():
    return pd.read_csv(ROOT / "reports" / "sql" / "loan_timing.csv")


def test_published_timing_covers_the_development_loans():
    table = published()
    assert table.month.tolist() == list(range(37))
    assert (table.bad_loans.sum(), table.repaid_loans.sum()) == (19_780, 138_213)
    bad, repaid = ecl.loan_timing(table.sample(frac=1, random_state=1))
    assert len(bad) == 36 and len(repaid) == 37 and bad.sum() == pytest.approx(1) == repaid.sum()
    assert bad[35] == pytest.approx((196 + 152) / 19_780) and repaid[0] == pytest.approx(3 / 138_213)


@pytest.mark.parametrize("made", [6, 12, 24, 30])
def test_remaining_risk_matches_what_happened(made):
    """With the real bad rate, the model must give back the share of open loans that went bad."""
    table = published()
    bad = table.bad_loans[table.month >= made].sum()
    still_open = bad + table.repaid_loans[table.month > made].sum()
    probability = table.bad_loans.sum() / (table.bad_loans.sum() + table.repaid_loans.sum())
    result = ecl.expected_credit_loss(12_000, 13, probability, made, ecl.loan_timing(table))
    assert result["chance_lifetime"] == pytest.approx(bad / still_open)


@pytest.mark.skipif(not DB.exists(), reason="run src/sql_layer.py first")
def test_published_timing_matches_a_separate_count():
    import duckdb
    with duckdb.connect(str(DB), read_only=True) as con:
        loans = con.execute("""
            SELECT is_bad, issue_month, last_payment_month
            FROM scorecard_sample JOIN loans USING (loan_id) WHERE sample = 'development'""").df()
    start, end = pd.to_datetime(loans.issue_month), pd.to_datetime(loans.last_payment_month)
    month = ((end.dt.year - start.dt.year) * 12 + end.dt.month - start.dt.month).fillna(0).clip(0, 36)
    for column, bad in (("bad_loans", 1), ("repaid_loans", 0)):
        counted = month[loans.is_bad == bad].value_counts().reindex(range(37), fill_value=0)
        assert published()[column].tolist() == counted.tolist()


@pytest.mark.skipif(not DB.exists(), reason="run src/sql_layer.py first")
def test_loss_given_default_matches_development_loans():
    import duckdb
    with duckdb.connect(str(DB), read_only=True) as con:
        observed = con.execute("""
            SELECT sum(net_principal_loss) / sum(funded_amnt - principal_received)
            FROM scorecard_sample JOIN loan_outcome USING (loan_id)
            WHERE sample = 'development' AND is_bad = 1""").fetchone()[0]
    assert ecl.LOSS_GIVEN_DEFAULT == pytest.approx(observed, abs=5e-4)


@pytest.mark.parametrize("change", [{"loan": 0}, {"probability": 1}, {"payments_made": 36},
                                    {"risk_ratio": 0}, {"loss_given_default": 1.1},
                                    {"days_past_due": -1}, {"late_default_chance": 1.1}])
def test_impossible_inputs_are_refused(change):
    inputs = {"loan": 1000, "yearly_rate_percent": 10, "probability": 0.1, "payments_made": 0,
              "timing": EVEN} | change
    with pytest.raises(ValueError):
        ecl.expected_credit_loss(**inputs)
