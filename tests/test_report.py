"""The published Word report matches the result tables it is built from."""
import re

import pandas as pd
import pytest
from docx import Document

import build_report
from sql_layer import ROOT


def content(document):
    return ([p.text for p in document.paragraphs]
            + [cell.text for t in document.tables for row in t.rows for cell in row.cells])


@pytest.fixture(scope="module")
def published():
    return content(Document(build_report.REPORT))


def test_published_report_is_up_to_date(published):
    assert content(build_report.build(build_report.load())) == published


@pytest.fixture(scope="module")
def tables():
    """The tables of the published report, by the text of their first cell."""
    return {t.rows[0].cells[0].text: t for t in Document(build_report.REPORT).tables}


def rows(table):
    return {r.cells[0].text: [c.text for c in r.cells[1:]] for r in table.rows}


def results(name):
    return [pd.read_csv(ROOT / "reports" / "validation" / folder / f"{name}.csv")
            for folder in ("validation", "final_test")]


# These read the result tables directly, so an error in build_report.py cannot hide by being
# in both the code and the saved report.
def test_limits_table(tables):
    shown = list(rows(tables["Check"]).values())[1:]
    assert [r[0] for r in shown] == ["0.90 to 1.10", "none", "up to 0.03", "none", "below 0.10"]
    for column, limits in zip((1, 3), results("limits")):
        assert [float(r[column]) for r in shown] == pytest.approx(limits.value.tolist(), abs=0.006)
        assert [r[column + 1].lower() for r in shown] == limits.result.tolist()


def test_limits_table_colours(tables):
    colours = {"Green": "DDF0E2", "Amber": "FCEBCB", "Red": "F8D5D3"}
    seen = set()
    for row in tables["Check"].rows[1:]:
        for cell in (row.cells[3], row.cells[5]):
            assert f'w:fill="{colours[cell.text]}"' in cell._tc.xml
            seen.add(cell.text)
    assert seen == set(colours)


def test_ranking_and_cutoff_tables(tables):
    ranking, cutoff = rows(tables["AUC"]), rows(tables["At 510"])
    for i, (models, cutoffs) in enumerate(zip(results("models"), results("cutoffs"))):
        assert [r[i] for r in list(ranking.values())[1:]] == [f"{auc:.3f}" for auc in models.auc]
        row = cutoffs.set_index("cutoff").loc[510]
        expected = {"Loans approved": f"{row.approval_rate:.1%}",
                    "Bad rate of approved loans": f"{row.bad_rate_approved:.1%}",
                    "Bad loans avoided": f"{row.bad_loans_avoided:.1%}",
                    "Good loans declined": f"{row.good_loans_declined:.1%}",
                    "Principal lost on approved loans, expected / actual":
                        f"{row.expected_loss_rate:.1%} / {row.actual_loss_rate:.1%}"}
        expected |= {f"Net result of approved loans at {c}% cost, USD million":
                     f"{row[f'net_result_musd_cost_{c}%']:.1f}" for c in (3, 5, 7)}
        for name, value in expected.items():
            assert cutoff[name][i] == value, name


def test_challenger_gain_in_both_years(published):
    gains = [m.set_index("model").auc["challenger"] - m.set_index("model").auc["scorecard"]
             for m in results("models")]
    assert f"better by {gains[0]:.3f} in 2014 and {gains[1]:.3f} in 2015" in " ".join(published)


def test_chart_shows_the_right_series():
    bands = results("score_bands")[1]
    figure = build_report.band_figure(bands)
    lines = {line.get_label(): line for line in figure.axes[0].lines}
    for name, column, colour in (("Predicted", "predicted_bad_rate", "#257de0"),
                                 ("Observed", "observed_bad_rate", "#f47230")):
        assert list(lines[name].get_ydata()) == pytest.approx((100 * bands[column]).tolist())
        assert lines[name].get_color() == colour


def test_groups_named_as_2015_only_are_complete(published):
    first, final = (s[s.flag & ~s.segment.str.contains("lendingclub")] for s in results("segments"))
    only = set(zip(final.segment, final.group)) - set(zip(first.segment, first.group))
    assert only == {("income", "[60000.0, 90000.0)"), ("income", "[90000.0, inf)"),
                    ("loan_amount", "[20000.0, inf)"), ("purpose", "car"), ("purpose", "vacation")}
    assert "from 0.83 to 0.90" in " ".join(published)
    assert "from 0.83 to 0.90" in (ROOT / "docs" / "validation_results.md").read_text(encoding="utf-8")


def test_report_states_the_main_findings_and_limits(published):
    text = " ".join(published)
    for phrase in ("0.645", "0.677", "12.4%", "14.9%", "4 of 10 score bands", "not Irish",
                   "not a regulatory IRB or IFRS 9 model", "not an independent validation"):
        assert phrase in text, phrase


def test_report_follows_the_tables():
    data = build_report.load()
    models = data["2015"]["models"]
    models.loc[models.model == "scorecard", "auc"] = 0.7111
    data["2015"]["cutoffs"].loc[data["2015"]["cutoffs"].cutoff == 510, "approval_rate"] = 0.4321
    text = " ".join(content(build_report.build(data)))
    assert "0.711" in text and "43.2%" in text


def test_no_contact_details_in_public_files():
    text = " ".join(content(Document(build_report.REPORT)))
    for file in ("README.md", "app.py", "src/app_pages.py"):
        text += (ROOT / file).read_text(encoding="utf-8")
    assert not re.search(r"[\w.]+@[\w.]+\.\w+|\+353|\b08\d{8}\b", text)
    assert Document(build_report.REPORT).core_properties.author == ""
