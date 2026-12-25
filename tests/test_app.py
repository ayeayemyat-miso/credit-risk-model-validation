"""The dashboard runs, and what it shows matches the published reports and the modules."""
import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app_pages
import ecl_illustration as ecl
import irish_mortgage as irish
from build_scorecard import EXAMPLES
from scorecard import Scorecard
from sql_layer import ROOT

FINAL = ROOT / "reports" / "validation" / "final_test"


def open_page(name):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(name).run()
    assert not app.exception and not app.error
    return app


def metrics(app):
    return {m.label: m.value for m in app.metric}


def text(app):
    return " ".join(m.value for m in app.markdown)


def field(items, label):
    return next(item for item in items if item.label.startswith(label))


@pytest.mark.parametrize("name", list(app_pages.PAGES))
def test_new_pages_open(name):
    assert open_page(name).title[0].value


def test_earlier_pages_open_and_carry_the_warning():
    app = open_page("Earlier version")
    control = app.segmented_control[0]
    contents = set()
    for page in list(control.options):
        app.segmented_control[0].set_value(page).run()
        assert not app.exception and not app.error, page
        assert "Do not read its ECL as an allowance" in text(app)
        assert app.metric, page
        contents.add(tuple(metrics(app)))
    assert len(contents) == len(control.options) == 4


def table(app, column):
    """The displayed table that has this column."""
    return next(d.value for d in app.dataframe if column in d.value.columns)


def test_earlier_version_amounts_are_right():
    warning, folder = text(open_page("Earlier version")), ROOT / "data" / "processed"
    loans = pd.read_parquet(folder / "rwa_results.parquet").query("loan_status == 'Current'")
    assert f"balance is only {loans.out_prncp_snapshot.sum() / 1e6:.1f} million" in warning
    assert "original loan amounts (36.1 million)" in warning
    if (folder / "loans_clean.parquet").exists():         # not in git
        amounts = pd.read_parquet(folder / "loans_clean.parquet", columns=["id", "funded_amnt"])
        assert amounts[amounts.id.isin(loans.id)].funded_amnt.sum() / 1e6 == pytest.approx(36.1, abs=0.05)


def test_overview_matches_the_reports():
    app = open_page("Overview")
    models = pd.read_csv(FINAL / "models.csv").set_index("model")
    card = models.loc["scorecard"]
    assert metrics(app) == {
        "Loans in the final test": f"{pd.read_csv(FINAL / 'score_bands.csv').loans.sum():,}",
        "AUC in the final test": f"{card.auc:.3f}", "AUC of FICO alone": f"{models.auc['FICO score alone']:.3f}",
        "Predicted / observed": f"{card.predicted_bad_rate / card.observed_bad_rate:.2f}"}
    assert f"predicted {card.predicted_bad_rate:.1%} bad loans in 2015 and {card.observed_bad_rate:.1%} went bad" \
        in text(app)


def test_examples_score_as_published():
    card = Scorecard.load(ROOT / "models" / "scorecard.json")
    published = pd.read_csv(ROOT / "reports" / "scorecard" / "example_applicants.csv")
    for name, row in {"Strong": 0, "Average": 1, "Weak": 2}.items():
        score, reasons, detail = app_pages.score_applicant(card, app_pages.EXAMPLES[name])
        assert score == published.score[row] == detail.Points.sum()
        assert "; ".join(reasons) == (published.reasons.fillna("")[row])
        for key, value in app_pages.EXAMPLES[name].items():
            assert EXAMPLES[key][row] == value


def test_scoring_page_reacts_to_inputs():
    app = open_page("Score an applicant")
    assert metrics(app)["Score"] == "516" and "at or above the example cut-off of 510" in text(app)
    field(app.number_input, "FICO").set_value(660).run()
    assert metrics(app)["Score"] == str(516 - 65 + 39) and "below the example cut-off" in text(app)
    app.multiselect[0].set_value([name for name in app_pages.FIELDS if name != "loan_amnt"]).run()
    assert not app.exception and "Annual income (USD): missing or not recognised" in text(app)
    assert metrics(app)["Score"] == str(39 + 43 + 44 + 48 + 53 + 53 + 36 + 55 + 53)


def test_scoring_page_rates():
    app = open_page("Score an applicant")
    app.segmented_control[0].set_value("Weak").run()
    shown, band = metrics(app), pd.read_csv(FINAL / "score_bands.csv").iloc[0]
    odds = 30 * 2 ** ((int(shown["Score"]) - 600) / 40)
    assert shown["Bad rate the scorecard predicts"] == f"{1 / (1 + odds):.1%}"
    assert shown["Observed bad rate of its score band"] == f"{band.observed_bad_rate:.1%}"
    assert (f"scoring 413 to 482 had a predicted bad rate of {band.predicted_bad_rate:.1%} on average, "
            f"and {band.observed_bad_rate:.1%} went bad") in text(app)


def test_similar_loans_come_from_the_right_band():
    bands = pd.read_csv(FINAL / "score_bands.csv")
    assert [app_pages.band_of(s, bands).score_band for s in (300, 482, 483, 516, 568, 569, 900)] \
        == [1, 1, 2, 5, 9, 10, 10]


def check_validation_page(app, folder, cutoff):
    models, limits, bands, cutoffs, segments = (
        pd.read_csv(folder / f"{name}.csv") for name in ("models", "limits", "score_bands", "cutoffs", "segments"))
    card, row = models[models.model == "scorecard"].iloc[0], cutoffs.set_index("cutoff").loc[cutoff]
    assert metrics(app) == {
        "AUC": f"{card.auc:.3f}", "Gini": f"{card.gini:.3f}", "KS": f"{card.ks:.3f}",
        "Predicted / observed": f"{card.predicted_bad_rate / card.observed_bad_rate:.2f}",
        "Loans approved": f"{row.approval_rate:.1%}", "Bad rate if approved": f"{row.bad_rate_approved:.1%}",
        "Bad loans avoided": f"{row.bad_loans_avoided:.1%}", "Good loans declined": f"{row.good_loans_declined:.1%}"}
    net = table(app, "Assumed yearly cost")
    assert net["Assumed yearly cost"].str[:2].tolist() == ["3%", "5%", "7%"]
    assert net.iloc[:, 1].tolist() == [row[f"net_result_musd_cost_{c}%"] for c in (3, 5, 7)]
    shown = table(app, "check")
    assert shown.value.tolist() == limits.value.tolist()
    assert shown.result.tolist() == [{"green": "✅ green", "amber": "⚠️ amber", "red": "⛔ red"}[r]
                                     for r in limits.result]
    pd.testing.assert_frame_equal(table(app, "model"), models[["model", "auc", "gini", "ks"]])
    groups = table(app, "segment")
    pd.testing.assert_frame_equal(groups, segments[list(groups.columns)])


def test_validation_page_matches_the_reports():
    app = open_page("Validation results")
    check_validation_page(app, FINAL, 510)
    assert "in every band" in text(app)
    app.select_slider[0].set_value(550).run()
    check_validation_page(app, FINAL, 550)
    app.segmented_control[0].set_value("2014 (used to choose the cut-off)").run()
    check_validation_page(app, FINAL.parent / "validation", app.select_slider[0].value)
    assert "in every band" not in text(app) and "was not blind" in text(app)


def test_caption_about_the_cutoff_follows_the_rule():
    app = open_page("Validation results")
    cutoffs = pd.read_csv(FINAL.parent / "validation" / "cutoffs.csv").set_index("cutoff")
    best = {cost: cutoffs[f"net_result_musd_cost_{cost}%"].idxmax() for cost in (5, 7)}
    assert any(f"{best[7]} was chosen on 2014 loans at a yearly cost of 7%. At 5% the same rule gives {best[5]}."
               in c.value for c in app.caption)


def test_band_chart_names_and_colours():
    bands = pd.read_csv(FINAL / "score_bands.csv")
    spec = app_pages.band_chart(bands).to_dict()
    assert spec["layer"][0]["encoding"]["color"]["scale"] \
        == {"domain": ["Predicted", "Observed"], "range": ["#257de0", "#f47230"]}
    rows = pd.DataFrame(next(iter(spec["datasets"].values())))
    for name, column in (("Predicted", "predicted_bad_rate"), ("Observed", "observed_bad_rate")):
        assert rows[rows["Bad rate"] == name].rate.tolist() == pytest.approx(bands[column].tolist())


def test_statement_about_every_band_is_true():
    bands = pd.read_csv(FINAL / "score_bands.csv")
    assert (bands.observed_bad_rate > bands.predicted_bad_rate).all()
    assert bands.observed_bad_rate.is_monotonic_decreasing


def check_loss_page(app, made, days=0, ratio=1.0, late=0.5):
    timing = ecl.loan_timing(pd.read_csv(ROOT / "reports" / "sql" / "loan_timing.csv"))
    result = ecl.expected_credit_loss(12_000, 13, 0.125, made, timing, days, ratio, late)
    loss, balance = result["expected_credit_loss"], result["balance"]
    assert metrics(app) == {"Stage": str(result["stage"]), "Expected loss (USD)": f"{loss:,.0f}",
                            "Balance now (USD)": f"{balance:,.0f}", "Expected loss / balance": f"{loss / balance:.1%}"}
    stages = table(app, "Stage")
    assert stages.Stage.str[0].tolist() == ["1", "2", "3"]
    assert stages["Chance of default"].tolist() == [result["chance_12_months"], result["chance_lifetime"], 1]
    assert stages["Expected loss (USD)"].tolist() \
        == [result["loss_12_months"], result["loss_lifetime"], result["loss_if_defaulted"]]
    return loss


def test_expected_loss_page_matches_the_module():
    app = open_page("Expected loss of one loan")
    on_time = check_loss_page(app, 6)
    field(app.slider, "Days").set_value(35).run()
    late = check_loss_page(app, 6, 35)
    field(app.number_input, "Chance that a loan this late").set_value(80.0).run()
    assert check_loss_page(app, 6, 35, late=0.8) > late
    field(app.slider, "Days").set_value(90).run()
    assert on_time < late < check_loss_page(app, 6, 90)
    field(app.slider, "Days").set_value(0).run()
    field(app.slider, "Payments").set_value(35).run()
    check_loss_page(app, 35)
    field(app.slider, "Payments").set_value(12).run()
    field(app.slider, "Risk").set_value(2.5).run()
    check_loss_page(app, 12, ratio=2.5)
    assert "held at 100%" not in text(app)
    field(app.number_input, "Chance of ever").set_value(90.0).run()
    assert "held at 100%" in text(app)


def test_irish_page():
    app = open_page("Irish mortgage rules")
    assert metrics(app) == {"Loan-to-income": "3.78x", "Loan-to-value": "85.0%",
                            "Highest loan within the limits": "€360,000"}
    field(app.number_input, "Loan").set_value(365_000).run()
    assert "Above the limit of 4x" in text(app) and "Above the limit of 90%" in text(app)
    assert "up to 15%" in text(app)
    field(app.selectbox, "Borrower").set_value("buy_to_let").run()
    assert not app.exception and "No limit applies" in text(app) and "up to 10%" in text(app)
    assert len(field(app.selectbox, "Type").options) == 3
    field(app.selectbox, "Borrower").set_value("second").run()
    for loan_type in ("bridging", "lifetime", "negative_equity", "switcher", "arrears"):
        field(app.selectbox, "Type").set_value(loan_type).run()
        assert not app.exception
        assert ("Monthly repayment" in [c for d in app.dataframe for c in d.value.columns]) \
            == (loan_type not in ("bridging", "lifetime")), loan_type
        assert (metrics(app)["Highest loan within the limits"] == "Exempt") == (loan_type in ("switcher", "arrears"))
        assert ("still owed on the same property" in text(app)) == (loan_type == "switcher")


def test_irish_repayments():
    app = open_page("Irish mortgage rules")
    field(app.number_input, "Other monthly").set_value(300).run()
    expected = irish.affordability(90_000, 340_000, 4, 30, 300, 2)
    shown = table(app, "Monthly repayment")
    assert shown["Monthly repayment"].tolist() == [expected["repayment"], expected["stressed_repayment"]]
    assert shown["Debt payments / gross income"].tolist() == [expected["share"], expected["stressed_share"]]
    assert any("no more than 35% of gross income" in c.value for c in app.caption)
    field(app.selectbox, "Borrower").set_value("buy_to_let").run()
    shown = table(app, "Monthly repayment")
    assert shown["Rent / repayment"].tolist() == pytest.approx([2000 / r for r in shown["Monthly repayment"]])
    assert any("at least 1.25 times the repayment" in c.value for c in app.caption)


def test_app_does_not_need_the_database():
    for file in ("app.py", "src/app_pages.py", "src/scorecard.py", "src/ecl_illustration.py",
                 "src/irish_mortgage.py"):
        code = (ROOT / file).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from) (duckdb|sql_layer|build_scorecard)", code, re.M), file
