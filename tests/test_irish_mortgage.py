"""Irish limits against the examples and figures on the Central Bank page."""
import pytest

import irish_mortgage as im


@pytest.mark.parametrize("buyer, income, highest", [
    ("first_time", 100_000, 400_000), ("second", 100_000, 350_000)])
def test_central_bank_income_examples(buyer, income, highest):
    at_limit = im.check_limits(buyer, income, highest, 1_000_000)
    assert at_limit["within_limits"] and at_limit["highest_loan"] == highest
    above = im.check_limits(buyer, income, highest + 1, 1_000_000)
    assert not above["within_limits"] and above["loan_to_value"]["within"]


@pytest.mark.parametrize("buyer, share, allowance", [
    ("first_time", 0.90, 0.15), ("second", 0.90, 0.15), ("buy_to_let", 0.70, 0.10)])
def test_deposit_limits_and_allowances(buyer, share, allowance):
    value = 300_000
    result = im.check_limits(buyer, 1_000_000, share * value, value)
    assert result["within_limits"] and result["allowance"] == allowance
    assert result["highest_loan"] == pytest.approx(share * value)
    assert not im.check_limits(buyer, 1_000_000, share * value + 1, value)["within_limits"]


def test_buy_to_let_has_no_income_limit():
    result = im.check_limits("buy_to_let", 20_000, 210_000, 300_000)
    assert result["within_limits"] and result["loan_to_income"]["within"] is None
    assert result["loan_to_income"]["ratio"] == 10.5


@pytest.mark.parametrize("loan_type, income_limit, value_limit", [
    ("standard", 3.5, 0.9), ("bridging", None, 0.9), ("lifetime", None, 0.9),
    ("negative_equity", 3.5, None), ("switcher", None, None), ("arrears", None, None)])
def test_exemptions(loan_type, income_limit, value_limit):
    result = im.check_limits("second", 50_000, 500_000, 500_000, loan_type)
    assert result["loan_to_income"]["limit"] == income_limit
    assert result["loan_to_value"]["limit"] == value_limit
    assert result["within_limits"] == (income_limit is None and value_limit is None)
    if loan_type in ("switcher", "arrears"):
        assert result["highest_loan"] is None


def test_only_sensible_combinations_are_possible():
    assert im.loan_types_for("buy_to_let") == ["standard", "switcher", "arrears"]
    assert "negative_equity" not in im.loan_types_for("first_time")
    assert im.loan_types_for("second") == list(im.LOAN_TYPES)
    for buyer, loan_type in (("buy_to_let", "negative_equity"), ("buy_to_let", "lifetime"),
                             ("first_time", "negative_equity")):
        with pytest.raises(ValueError):
            im.check_limits(buyer, 50_000, 1_000_000, 333_333, loan_type)


@pytest.mark.parametrize("value", [333_333, 400_000, 123_457, 299_999])
def test_the_highest_loan_shown_is_within_the_limits(value):
    highest = im.check_limits("first_time", 500_000, 1000, value)["highest_loan"]
    assert highest == int(highest)
    assert im.check_limits("first_time", 500_000, highest, value)["within_limits"]
    assert not im.check_limits("first_time", 500_000, highest + 1, value)["within_limits"]


def test_guide_figures_and_sources():
    assert im.OWN_ASSUMPTIONS == {"stress_points": 2.0, "repayment_share": 0.35, "rent_cover": 1.25}
    links = " ".join(im.SOURCES.values())
    assert "/2026/si/141/" in links and "/2022/si/546/" in links and "centralbank.ie" in links


def test_the_tighter_limit_sets_the_highest_loan():
    assert im.check_limits("first_time", 80_000, 100_000, 300_000)["highest_loan"] == 270_000
    assert im.check_limits("first_time", 60_000, 100_000, 300_000)["highest_loan"] == 240_000


def test_repayment_by_hand():
    assert im.monthly_repayment(1200, 0, 1) == 100
    # Two months at 1% a month: 1000 = p / 1.01 + p / 1.01^2.
    assert im.monthly_repayment(1000, 12, 2 / 12) == pytest.approx(1000 / (1 / 1.01 + 1 / 1.01 ** 2))
    # The balance is exactly paid off after the last month.
    balance, payment = 300_000, im.monthly_repayment(300_000, 4, 30)
    for _ in range(360):
        balance = balance * (1 + 4 / 1200) - payment
    assert balance == pytest.approx(0, abs=1e-4)


def test_affordability_and_rent_cover():
    result = im.affordability(60_000, 120_000, 0, 10, other_debt=250, stress_points=3)
    assert result["repayment"] == 1000 and result["share"] == pytest.approx(0.25)
    assert result["stressed_repayment"] == pytest.approx(im.monthly_repayment(120_000, 3, 10))
    assert result["stressed_share"] == pytest.approx((result["stressed_repayment"] + 250) / 5000)
    assert im.rent_cover(1500, 1000) == 1.5


@pytest.mark.parametrize("call", [
    lambda: im.check_limits("first_time", 0, 1, 1), lambda: im.check_limits("first_time", 1, 1, 0),
    lambda: im.check_limits("buy_to_let", 1, 1, 1, "bridging"),
    lambda: im.monthly_repayment(1, -1, 1), lambda: im.monthly_repayment(1, 1, 0),
    lambda: im.affordability(0, 1, 1, 1), lambda: im.rent_cover(-1, 1)])
def test_impossible_inputs_are_refused(call):
    with pytest.raises(ValueError):
        call()


def test_module_does_not_use_the_us_scorecard():
    source = open(im.__file__, encoding="utf-8").read()
    assert "import scorecard" not in source and "probability_of_bad" not in source
