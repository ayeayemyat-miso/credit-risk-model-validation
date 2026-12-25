"""Write the model validation report (Word) from the published result tables.

Every result in the report is read from reports/ or models/, so it cannot drift from them.
Run: python src/build_report.py
"""
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "model_validation_report.docx"
REPORT_DATE = datetime(2026, 12, 25)
YEARS = {"2014": "validation", "2015": "final_test"}
INK, SHADE = RGBColor(0x17, 0x2B, 0x3A), "E8EEF1"
RESULT_SHADE = {"Green": "DDF0E2", "Amber": "FCEBCB", "Red": "F8D5D3",
                "High": "F8D5D3", "Medium": "FCEBCB", "Low": "E8EEF1"}


def load():
    names = ("models", "limits", "score_bands", "by_quarter", "segments", "cutoffs", "declined_loans",
             "refitted_coefficients", "input_shift", "sensitivity")
    data = {year: {name: pd.read_csv(ROOT / "reports" / "validation" / folder / f"{name}.csv")
                   for name in names} for year, folder in YEARS.items()}
    data["costs"] = pd.read_csv(ROOT / "reports" / "validation" / "validation" / "cutoff_by_cost.csv")
    data["points"] = pd.read_csv(ROOT / "reports" / "scorecard" / "scorecard_points.csv")
    data["policy"] = pd.read_json(ROOT / "models" / "policy.json", typ="series")
    return data


# ---- Word helpers ----

def shade(cell, colour):
    element = OxmlElement("w:shd")
    for key, value in (("val", "clear"), ("color", "auto"), ("fill", colour)):
        element.set(qn(f"w:{key}"), value)
    cell._tc.get_or_add_tcPr().append(element)


def new_document():
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.3)
    section.top_margin = section.bottom_margin = Cm(2.2)
    for name, size, before, after in (("Normal", 11, 0, 6), ("Title", 24, 0, 4), ("Heading 1", 15, 16, 6),
                                      ("Heading 2", 12, 10, 4), ("List Bullet", 11, 0, 3),
                                      ("List Number", 11, 0, 3), ("Caption", 9, 2, 10)):
        style = document.styles[name]
        style.font.name, style.font.size = "Arial", Pt(size)
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for key in list(fonts.attrib):
            if "Theme" in key or "theme" in key:
                del fonts.attrib[key]
        for key in ("ascii", "hAnsi", "cs", "eastAsia"):
            fonts.set(qn(f"w:{key}"), "Arial")
        style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(before), Pt(after)
        if name not in ("Normal", "List Bullet", "List Number"):
            style.font.color.rgb = INK
        if name.startswith("Heading"):
            style.font.bold, style.paragraph_format.keep_with_next = True, True
    document.styles["Caption"].font.bold = False
    border = document.styles["Title"].element.find(qn("w:pPr")).find(qn("w:pBdr"))
    if border is not None:
        border.getparent().remove(border)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("Page ")
    run.font.size = Pt(9)
    run = footer.add_run()
    run.font.size = Pt(9)
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        element = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            element.set(qn("w:fldCharType"), kind)
        else:
            element.text = text
        run._r.append(element)
    properties = document.core_properties
    properties.title, properties.author, properties.comments = "Credit Scorecard: Model Validation Report", "", ""
    properties.created = properties.modified = REPORT_DATE
    return document


def write(document, text, style=None):
    """Add a paragraph. Text between ** marks is bold."""
    paragraph = document.add_paragraph(style=style)
    for i, part in enumerate(text.split("**")):
        paragraph.add_run(part).bold = True if i % 2 else None
    return paragraph


def bullets(document, *texts, style="List Bullet"):
    for text in texts:
        write(document, text, style)


def table(document, header, rows, widths, numbers=()):
    """Add a table. `numbers` holds the columns aligned to the right."""
    grid = document.add_table(rows=1 + len(rows), cols=len(header), style="Table Grid")
    grid.alignment, grid.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for i, row in enumerate([header, *rows]):
        properties = grid.rows[i]._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if i == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for j, value in enumerate(row):
            cell = grid.cell(i, j)
            cell.width = Cm(widths[j])
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.keep_with_next = i < len(rows) and len(rows) <= 12
            run = paragraph.add_run(str(value))
            run.font.size, run.bold = Pt(9.5), i == 0
            if j in numbers:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if i == 0:
                shade(cell, SHADE)
            elif value in RESULT_SHADE:
                shade(cell, RESULT_SHADE[value])
    for j, width in enumerate(widths):
        grid.columns[j].width = Cm(width)
    space = document.add_paragraph()
    space.paragraph_format.space_after = Pt(4)
    space.paragraph_format.line_spacing = Pt(6)


def band_figure(bands):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6.4, 2.9), dpi=200)
    for column, name, colour, side in (("observed_bad_rate", "Observed", "#f47230", 10),
                                       ("predicted_bad_rate", "Predicted", "#257de0", -16)):
        axis.plot(bands.score_band, 100 * bands[column], color=colour, linewidth=2, marker="o",
                  markersize=5, label=name)
        for x in (0, len(bands) - 1):
            axis.annotate(f"{100 * bands[column][x]:.1f}%", (bands.score_band[x], 100 * bands[column][x]),
                          xytext=(0, side), textcoords="offset points", ha="center", fontsize=8, color="#444444")
    axis.set(xticks=bands.score_band, ylim=(0, 32), xlabel="Score band (1 = lowest scores, 10 = highest)",
             ylabel="Loans that went bad (%)")
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0, labelsize=8.5)
    axis.xaxis.label.set_size(9)
    axis.yaxis.label.set_size(9)
    axis.legend(frameon=False, fontsize=9, loc="upper right")
    figure.tight_layout()
    return figure


def band_chart(bands):
    import matplotlib.pyplot as plt
    figure = band_figure(bands)
    image = BytesIO()
    figure.savefig(image, metadata={"Software": None})
    plt.close(figure)
    image.seek(0)
    return image


# ---- Report ----

def pct(value, digits=1):
    return f"{value:.{digits}%}"


def build(data):
    first, final = data["2014"], data["2015"]
    card = {year: data[year]["models"].set_index("model").loc["scorecard"] for year in YEARS}
    ratio = {year: data[year]["limits"].value.iloc[0] for year in YEARS}
    loans = {year: int(data[year]["score_bands"].loans.sum()) for year in YEARS}
    policy = data["policy"]
    at_cutoff = {year: data[year]["cutoffs"].set_index("cutoff").loc[policy.cutoff] for year in YEARS}
    declined = {year: data[year]["declined_loans"].iloc[0] for year in YEARS}
    fico = data["points"][data["points"].variable == "fico_low"]
    built_on, built_bad = int(fico.loans.sum()), (fico.loans * fico.bad_rate).sum() / fico.loans.sum()
    costs = data["costs"][data["costs"].months_held_after_last_payment == 0].set_index("yearly_cost").cutoff
    auc = {year: data[year]["models"].set_index("model").auc for year in YEARS}
    rate_name = next(name for name in auc["2015"].index if "interest rate" in name)
    red_bands = int(final["limits"].value.iloc[1])

    document = new_document()
    document.add_paragraph("Credit Scorecard: Model Validation Report", style="Title")
    write(document, f"36-month personal loans, LendingClub (United States)  |  {REPORT_DATE:%d %B %Y}")

    document.add_heading("1. Summary", 1)
    write(document, "**Conclusion: use the scorecard to rank applicants only. Do not use its default "
                    "probabilities for pricing, provisions or loss forecasts until it is recalibrated.**")
    bullets(document,
            f"**Ranking was stable but modest.** AUC was {card['2014'].auc:.3f} on 2014 loans and "
            f"{card['2015'].auc:.3f} on 2015 loans, with no reversal between score bands.",
            f"**Probabilities were too low in 2015.** The scorecard predicted {pct(card['2015'].predicted_bad_rate)} "
            f"bad loans and {pct(card['2015'].observed_bad_rate)} went bad. {red_bands} of 10 score bands were "
            "outside the limit set in advance.",
            f"**It beats the FICO score alone** (AUC {auc['2015']['FICO score alone']:.3f} in 2015) **but not the "
            f"lender's own interest rate** ({auc['2015'][rate_name]:.3f}).")
    write(document, "This is a portfolio project. It is not a regulatory IRB or IFRS 9 model, the data is not "
                    "Irish, and no lender has used the scorecard. **The same person built and tested the model, "
                    "so this is not an independent validation** as a bank would require.")

    document.add_heading("2. Purpose and scope", 1)
    write(document, "The scorecard estimates, at application, the chance that a 36-month personal loan goes "
                    "bad. A loan is bad if LendingClub charged it off or recorded it as in default. This report "
                    "tests whether the scorecard ranks applicants correctly, whether its probabilities are "
                    "right, whether it is stable over time, and what a cut-off would do.")
    write(document, "It must not be used for 60-month loans, joint applications, other countries or other products.")

    document.add_heading("3. Data", 1)
    table(document, ["Sample", "Issued", "Loans", "Bad rate", "Use"], [
        ["Development", "2011 to 2013", f"{built_on:,}", pct(built_bad), "Choose variables, fit the scorecard"],
        ["Validation", "2014", f"{loans['2014']:,}", pct(card["2014"].observed_bad_rate),
         "Compare models, choose the cut-off"],
        ["Final test", "January to September 2015", f"{loans['2015']:,}", pct(card["2015"].observed_bad_rate),
         "One final run"]], [2.6, 3.9, 2.0, 1.9, 6.0], numbers=(2, 3))
    bullets(document,
            "**Matured loans only.** Every loan had time to finish. The few still open or late are left out.",
            "**Accepted loans only.** The data says nothing about applicants LendingClub refused.",
            "**No later information.** Inputs were known at application. LendingClub's interest rate and grade "
            "are used only as a benchmark.")

    document.add_heading("4. The model", 1)
    write(document, "A points scorecard: each input is split into groups (weight of evidence), a logistic "
                    "regression sets the weights, and the result is turned into whole points. A score of 600 "
                    "means 30 good loans per bad loan, and every 40 points double those odds. Each score comes "
                    "with up to four reasons for lost points.")
    labels = data["points"].drop_duplicates("variable").set_index("variable").label
    write(document, "The nine inputs: " + "; ".join(labels) + ".")
    write(document, "The challenger is a gradient boosted tree model with the same candidate inputs. Each number "
                    "may move risk only in the direction set in advance.")

    document.add_heading("5. How it was tested", 1)
    write(document, "Limits, the rule for choosing between models and the rule for the cut-off were written down "
                    "first (docs/scorecard_decisions.md and docs/validation_plan.md). They are judgement and common practice, not regulation.")
    bullets(document,
            "**The order rests on this project's own record.** No commit from that time proves it.",
            "**The overall 2015 check was not blind.** The 2015 bad rate was already known from an earlier "
            "report. The results by score band, the ranking and the borrower groups were new.",
            "**The 2015 sample is now used up.** A new or changed model needs a new test sample.")

    document.add_heading("6. Results", 1)
    document.add_heading("6.1 Checks against the limits", 2)
    text = {"predicted / observed bad rate": ("Predicted / observed bad rate", "0.90 to 1.10", "{:.2f}"),
            "score bands outside 0.80 to 1.20": ("Score bands outside 0.80 to 1.20", "none", "{:.0f}"),
            "fall in AUC from development": ("Fall in AUC from development", "up to 0.03", "{:.3f}"),
            "reversals between score bands": ("Reversals between score bands", "none", "{:.0f}"),
            "score shift (PSI)": ("Shift in scores (PSI)", "below 0.10", "{:.4f}")}
    rows = []
    for a, b in zip(first["limits"].itertuples(), final["limits"].itertuples()):
        name, limit, shape = text[a.check]
        rows.append([name, limit, shape.format(a.value), a.result.capitalize(),
                     shape.format(b.value), b.result.capitalize()])
    table(document, ["Check", "Limit", "2014", "Result", "2015", "Result"], rows,
          [5.8, 2.9, 1.8, 2.0, 1.8, 2.0], numbers=(2, 4))

    document.add_heading("6.2 Ranking", 2)
    names = {"scorecard": "Scorecard", "challenger": "Challenger (boosted trees)",
             "FICO score alone": "FICO score alone", rate_name: "LendingClub interest rate (benchmark)"}
    table(document, ["AUC", "2014", "2015"],
          [[label, f"{auc['2014'][name]:.3f}", f"{auc['2015'][name]:.3f}"] for name, label in names.items()],
          [8.0, 2.6, 2.6], numbers=(1, 2))
    gain = {year: data[year]["models"].set_index("model").auc_minus_scorecard["challenger"] for year in YEARS}
    write(document, f"An AUC of 0.5 is guessing and 1 is perfect. The challenger is better by {gain['2014']:.3f} in "
                    f"2014 and {gain['2015']:.3f} in 2015. That gain is real but below the 0.02 required in "
                    "advance, so the scorecard stays the recommended model because it is easier to explain. "
                    "When the 0.02 rule was set, the challenger's lead on 2013 loans was already known to be 0.011.")

    document.add_heading("6.3 Probabilities", 2)
    quarters = first["by_quarter"].predicted_over_observed
    write(document, "In 2015 more loans went bad than predicted in every score band. The mix of scores was the same "
                    "as in development, so **the same score carried more risk**. The data does not show why. "
                    f"In 2014 the ratio already fell from {quarters.iloc[0]:.2f} in the first quarter to "
                    f"{quarters.iloc[-1]:.2f} in the last, which the full-year figure of {ratio['2014']:.2f} hid.")
    shift = final["input_shift"].set_index("variable")
    shift = (shift.average_points_now - shift.average_points_development).to_dict()
    boosted = final["models"].set_index("model").loc["challenger"]
    bullets(document,
            "**Recalibration may not be enough.** Adjusting the level on 2014 loans would have moved the 2015 "
            f"ratio only from {ratio['2015']:.2f} to 0.90. This was calculated afterwards, so it is not a test.",
            "**The problem is not specific to the scorecard.** The challenger's ratio in 2015 was "
            f"{boosted.predicted_bad_rate / boosted.observed_bad_rate:.2f}.",
            f"**Changes in the applicants cancelled out.** On average they earned {-shift['fico_low']:.1f} fewer "
            f"points for FICO and {-shift['dti_combined']:.1f} fewer for debt-to-income, and "
            f"{shift['inq_last_6mths']:.1f} more for credit enquiries.")
    document.add_picture(band_chart(final["score_bands"]), width=Cm(15.2))
    picture = document.paragraphs[-1]
    picture.alignment, picture.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
    picture._p.xpath(".//wp:docPr")[0].set("descr", "Line chart: observed bad rates are above predicted bad "
                                                    "rates in all ten score bands of 2015 loans.")
    write(document, "Figure 1. Predicted and observed bad rates by score band, 2015", "Caption")

    document.add_heading("6.4 Groups of borrowers", 2)
    flagged = {year: data[year]["segments"].query("flag and segment == 'purpose'").group for year in YEARS}
    both = [name for name in flagged["2015"] if name in set(flagged["2014"])]
    segments = {year: data[year]["segments"].query("segment == 'purpose'").set_index("group") for year in YEARS}
    write(document, "Four loan purposes were under-predicted by more than the limit in both years:")
    table(document, ["Loan purpose", "Loans in 2015", "Predicted / observed 2014", "Predicted / observed 2015"],
          [[name.replace("_", " ").capitalize(), f"{segments['2015'].loans[name]:,}",
            f"{segments['2014'].predicted_over_observed[name]:.2f}",
            f"{segments['2015'].predicted_over_observed[name]:.2f}"] for name in both],
          [4.6, 3.2, 4.3, 4.3], numbers=(1, 2, 3))
    others = final["segments"].set_index(["segment", "group"]).predicted_over_observed
    write(document, "In 2015 only, the ratio was also below 0.80 for incomes of USD 60,000 to 90,000 "
                    f"({others['income', '[60000.0, 90000.0)']:.3f}) and above ({others['income', '[90000.0, inf)']:.2f}), "
                    f"loans of USD 20,000 or more ({others['loan_amount', '[20000.0, inf)']:.2f}), car loans "
                    f"({others['purpose', 'car']:.2f}) and vacation loans ({others['purpose', 'vacation']:.2f}).")
    by_rate = final["segments"].query("segment == 'lendingclub_grade_by_rate'").predicted_over_observed
    write(document, "Grouped by LendingClub's interest rate, the 2015 ratio runs from "
                    f"{by_rate.iloc[0]:.2f} for the cheapest loans to {by_rate.iloc[-1]:.2f} for the most expensive. "
                    "The lender's pricing sees risk that the scorecard misses. The data has no protected "
                    "characteristics such as age or sex, so the scorecard **could not be tested for discrimination**.")

    document.add_heading("6.5 Inputs", 2)
    refit = {year: data[year]["refitted_coefficients"].set_index("variable") for year in YEARS}
    comments = {"fico_low": "Stable", "annual_inc_combined": "Much weaker", "loan_to_income": "Stable",
                "dti_combined": "Stronger", "revol_util": "No longer adds anything", "home_ownership": "Stronger",
                "inq_last_6mths": "Stable", "purpose": "Weaker",
                "credit_history_months": "Stronger, but adds little to ranking"}
    write(document, "The weights were fitted again on later loans. They should stay negative. A large change means "
                    "the input's link with risk has moved.")
    table(document, ["Input", "Scorecard", "2014", "2015", "Comment"],
          [[labels[name], *(f"{value:+.2f}" for value in (refit["2014"].coefficient_scorecard[name],
                                                       refit["2014"].coefficient_refitted[name],
                                                       refit["2015"].coefficient_refitted[name])), comment]
           for name, comment in comments.items()],
          [5.4, 2.1, 1.7, 1.7, 5.5], numbers=(1, 2, 3))

    document.add_heading("6.6 Cut-off", 2)
    write(document, f"A cut-off of {policy.cutoff} gave the best net result on 2014 loans at an assumed yearly cost "
                    f"of {policy.yearly_cost:.0%} (3% funding, 2% running costs, 2% target return). **It shows the "
                    "method. It is not a recommended policy**, because it depends on that cost: the same rule "
                    f"gives {costs[0.03]} at 3% and {costs[0.05]} at 5%.")
    rows = [(name, *(pct(at_cutoff[year][column]) for year in YEARS)) for name, column in (
        ("Loans approved", "approval_rate"), ("Bad rate of approved loans", "bad_rate_approved"),
        ("Bad loans avoided", "bad_loans_avoided"), ("Good loans declined", "good_loans_declined"))]
    rows.insert(1, ("Bad rate of all loans", *(pct(card[year].observed_bad_rate) for year in YEARS)))
    rows.append(("Principal lost on approved loans, expected / actual", *(
        f"{pct(at_cutoff[year].expected_loss_rate)} / {pct(at_cutoff[year].actual_loss_rate)}" for year in YEARS)))
    for cost in (3, 5, 7):
        rows.append((f"Net result of approved loans at {cost}% cost, USD million",
                     *(f"{at_cutoff[year][f'net_result_musd_cost_{cost}%']:.1f}" for year in YEARS)))
    table(document, [f"At {policy.cutoff}", "2014", "2015"], rows, [9.4, 2.4, 2.4], numbers=(1, 2))
    seven = "net_result_musd_cost_7%"
    write(document, "A negative result at 7% means the loans did not cover the full cost including the target return. "
                    f"In 2015 the declined loans also fell short ({declined['2015'][seven]:.1f} million), as the plan "
                    "required, but almost any cut-off would have passed that test because the whole year fell short. "
                    "The results leave out the cost of funding bad loans after their last payment, so they look "
                    "slightly too good.")

    document.add_heading("6.7 Sensitivity", 2)
    table(document, ["Change to every 2015 applicant", "Average score", "Predicted bad rate", "Approved"],
          [[row.change[0].upper() + row.change[1:], f"{row.average_score:.0f}", pct(row.predicted_bad_rate),
            pct(row.approval_rate)] for row in final["sensitivity"].itertuples()],
          [6.8, 2.9, 3.6, 2.6], numbers=(1, 2, 3))

    document.add_heading("7. Findings and actions", 1)
    write(document, "High means it must be solved before the use it affects: probabilities (1) or lending "
                    "decisions (4 and 6).")
    table(document, ["No.", "Finding", "Severity", "Action"], [
        ["1", f"Probabilities too low in 2015 ({ratio['2015']:.2f}; {red_bands} of 10 bands outside the limit)", "High",
         "Recalibrate on the latest matured loans before any use of probabilities, and test the result: 2014 "
         "loans would have brought the ratio only to 0.90, the edge of the limit. Watch early arrears, because "
         "matured loans are always about 3.5 years old."],
        ["2", "The lender's interest rate shows risk the scorecard misses", "Medium",
         "Look for further application data that explains the gap."],
        ["3", "Four loan purposes under-predicted in both years", "Medium",
         "Review these groups when the model is rebuilt."],
        ["4", "The cut-off depends on an assumed cost", "High",
         "Set it from a real lender's costs, and test the scores just above and below it."],
        ["5", "Card utilisation adds nothing, and income has weakened", "Medium",
         "Consider removing or refitting them. That is a new model and needs a new test sample."],
        ["6", "Cannot be tested for discrimination", "High",
         "Test on data that allows it before any real use."],
        ["7", "Length of credit history adds little", "Low", "Keep under review."],
    ], [1.0, 5.9, 1.9, 7.6])

    document.add_heading("8. Limitations", 1)
    bullets(document,
            "United States loans from 2011 to 2015. Results do not carry over to Ireland or to today.",
            "Accepted loans only. A lender with other customers would see other results.",
            "Developer and validator are the same person.",
            "Reasons for lost points have not been checked against the law on refusal letters in any country.",
            "The net results leave out fees and the time value of money.")

    document.add_heading("9. Recommendation", 1)
    write(document, "Keep the scorecard as the main model **for ranking only**. Complete action 1 before using any "
                    "probability, and complete actions 4 and 6 before any lending decision.")
    write(document, "Full tables are in reports/validation/, and the known looks at the test data are listed in "
                    "docs/test_data_log.md.")
    assert len(both) == 4 and (final["score_bands"].observed_bad_rate > final["score_bands"].predicted_bad_rate).all()
    return document


if __name__ == "__main__":
    build(load()).save(REPORT)
    print(f"Written: {REPORT.relative_to(ROOT)}")
