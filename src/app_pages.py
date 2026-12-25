"""Dashboard pages: scorecard, validation, one-loan expected loss, Irish mortgage rules.

They read the published reports and the saved scorecard only. No database is needed.
"""
import altair as alt
import pandas as pd
import streamlit as st

import ecl_illustration as ecl
import irish_mortgage as irish
from scorecard import Scorecard, probability_of_bad

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#666666", "#e7e7e7"
RESULT = {"green": "✅ green", "amber": "⚠️ amber", "red": "⛔ red"}

FIELDS = {     # name: (whole number?, lowest, highest, step, help)
    "fico_low": (True, 300, 850, 5, "US credit score, 300 to 850. The scorecard was built on 660 and above."),
    "annual_inc_combined": (True, 1, 10_000_000, 1000, None),
    "loan_amnt": (True, 1000, 35_000, 500, "USD 1,000 to 35,000 in the loans used to build the scorecard."),
    "dti_combined": (False, 0.0, 100.0, 1.0, "Monthly debt payments as a share of monthly income, "
                     "before this loan and without any mortgage."),
    "revol_util": (False, 0.0, 200.0, 5.0, "Card balances as a share of card limits."),
    "inq_last_6mths": (True, 0, 50, 1, None),
    "credit_history_months": (True, 0, 900, 12, None),
}
EXAMPLES = {
    "Average": dict(fico_low=700, annual_inc_combined=60000, loan_amnt=12000, dti_combined=17.0,
                    revol_util=55.0, inq_last_6mths=1, credit_history_months=170,
                    purpose="debt_consolidation", home_ownership="RENT"),
    "Strong": dict(fico_low=770, annual_inc_combined=95000, loan_amnt=10000, dti_combined=7.0,
                   revol_util=15.0, inq_last_6mths=0, credit_history_months=260,
                   purpose="car", home_ownership="MORTGAGE"),
    "Weak": dict(fico_low=665, annual_inc_combined=38000, loan_amnt=14000, dti_combined=24.0,
                 revol_util=90.0, inq_last_6mths=2, credit_history_months=70,
                 purpose="debt_consolidation", home_ownership="RENT"),
}


def caveat(text):
    st.markdown(f'<div class="caveat">{text}</div>', unsafe_allow_html=True)


def score_applicant(card, applicant):
    """Score, reasons and points of one applicant (None means not known)."""
    frame = pd.DataFrame([applicant])
    income = applicant["annual_inc_combined"]
    frame["loan_to_income"] = applicant["loan_amnt"] / income if income else None
    points = card.points_table(frame).iloc[0]
    detail = pd.DataFrame({
        "Characteristic": [c.label for c in card.characteristics],
        "Range or group": [c.bin_labels()[c.bin_index(frame[c.name])[0]].replace("_", " ")
                           + (" (not known: riskiest group)" if c.is_unknown(frame[c.name])[0] else "")
                           for c in card.characteristics],
        "Points": points.to_numpy(),
        "Average points": [c.average_points for c in card.characteristics]})
    return int(points.sum()), card.reasons(frame).iloc[0], detail


def band_of(score, bands):
    """The published score band that holds this score. Scores above every band use the last one."""
    inside = bands[score <= bands.highest_score]
    return (inside if len(inside) else bands).iloc[0 if len(inside) else -1]


def page_overview(root, read_csv):
    st.title("Credit scorecard and model validation")
    st.markdown("Which personal loan applicants are likely not to repay, and how far can the "
                "model be trusted? Built on LendingClub loans from the United States, tested on "
                "later years.")
    caveat("<strong>Portfolio project.</strong> The data is American, not Irish. This is not a "
           "regulatory IRB or IFRS 9 model and not a lending tool.")
    models = read_csv(root / "reports/validation/final_test/models.csv").set_index("model")
    limits = read_csv(root / "reports/validation/final_test/limits.csv").set_index("check")
    card, fico = models.loc["scorecard"], models.loc["FICO score alone"]
    columns = st.columns(4)
    columns[0].metric("Loans in the final test", "194,357", help="January to September 2015")
    columns[1].metric("AUC in the final test", f"{card.auc:.3f}",
                      help="0.5 is guessing and 1 is perfect ranking.")
    columns[2].metric("AUC of FICO alone", f"{fico.auc:.3f}")
    columns[3].metric("Predicted / observed",
                      f"{limits.loc['predicted / observed bad rate', 'value']:.2f}")
    st.subheader("What the tests showed")
    st.markdown(
        "- **Ranking held up, but it is modest.** The scorecard ranks applicants better than the "
        "FICO score alone and worse than LendingClub's own pricing.\n"
        f"- **Probabilities were too low.** It predicted {card.predicted_bad_rate:.1%} bad loans "
        f"in 2015 and {card.observed_bad_rate:.1%} went bad. Recalibrate before using them.\n"
        "- **Recommendation:** use the score for ranking only.")
    st.subheader("Pages")
    st.markdown(
        "- **Score an applicant:** points, score and the reasons for a low score.\n"
        "- **Validation results:** how the scorecard did in 2014 and 2015.\n"
        "- **Expected loss of one loan:** how a default probability becomes an expected loss.\n"
        "- **Irish mortgage rules:** Central Bank of Ireland limits. Rules only, no default model.\n"
        "- **Earlier version:** the first version of this project, kept for reference.")


def page_score(root, read_csv):
    st.title("Score an applicant")
    st.markdown("For 36-month US personal loans.")
    card = Scorecard.load(root / "models" / "scorecard.json")
    labels = {c.name: c.label for c in card.characteristics} | {"loan_amnt": "Loan amount (USD)"}
    groups = {c.name: sorted(name for names in c.categories for name in names)
              for c in card.characteristics if c.kind == "category"}

    chosen = st.segmented_control("Start from an example", list(EXAMPLES), default="Average",
                                  required=True)
    start, applicant = EXAMPLES[chosen], {}
    columns = st.columns(3)
    for i, (name, (whole, low, high, step, note)) in enumerate(FIELDS.items()):
        applicant[name] = columns[i % 3].number_input(
            labels[name], low, high, start[name], step, help=note, key=f"{chosen}_{name}",
            format="%d" if whole else "%.1f")
    for i, name in enumerate(groups, start=len(FIELDS)):
        applicant[name] = columns[i % 3].selectbox(
            labels[name], groups[name], groups[name].index(start[name]), key=f"{chosen}_{name}",
            format_func=lambda text: text.replace("_", " ").capitalize())
    unknown = st.multiselect("Not known", [name for name in FIELDS if name != "loan_amnt"],
                             format_func=labels.get, key=f"{chosen}_unknown",
                             help="Scored as the riskiest group, whatever the box above says.")
    applicant |= dict.fromkeys(unknown)

    score, reasons, detail = score_applicant(card, applicant)
    policy = pd.read_json(root / "models" / "policy.json", typ="series")
    band = band_of(score, read_csv(root / "reports/validation/final_test/score_bands.csv"))
    st.divider()
    columns = st.columns(3)
    columns[0].metric("Score", score, help="Higher is safer. 600 points mean 30 good loans per bad "
                      "loan, and every 40 points double those odds.")
    columns[1].metric("Bad rate the scorecard predicts", f"{probability_of_bad(score):.1%}")
    columns[2].metric("Observed bad rate of its score band", f"{band.observed_bad_rate:.1%}",
                      help="2015 loans, split into ten score bands of equal size.")
    side = "at or above" if score >= policy.cutoff else "below"
    st.markdown(f"The score is **{side} the example cut-off of {policy.cutoff}**. The cut-off assumes "
                f"a yearly cost of {policy.yearly_cost:.0%} and is an illustration, not a lending decision.")
    caveat(f"<strong>Use the score to rank applicants, not to price a loan.</strong> In 2015, loans "
           f"scoring {band.lowest_score:.0f} to {band.highest_score:.0f} had a predicted bad rate of "
           f"{band.predicted_bad_rate:.1%} on average, and {band.observed_bad_rate:.1%} went bad.")

    st.subheader("Main reasons for lost points")
    st.markdown("\n".join(f"{i}. {text}" for i, text in enumerate(reasons, 1))
                or "No characteristic is clearly below the average approved loan.")
    st.caption("Up to four, compared with the average approved loan.")
    st.subheader("Points")
    st.dataframe(detail, hide_index=True, width="stretch", column_config={
        "Average points": st.column_config.NumberColumn(format="%.0f")})


def band_chart(bands):
    names = {"predicted_bad_rate": "Predicted", "observed_bad_rate": "Observed"}
    data = bands.rename(columns=names).melt(["score_band", "lowest_score", "highest_score", "loans"],
                                            list(names.values()), "Bad rate", "rate")
    base = alt.Chart(data).encode(
        x=alt.X("score_band:O", title="Score band (1 = lowest scores, 10 = highest)",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate:Q", title="Loans that went bad", axis=alt.Axis(format=".0%", tickCount=5),
                scale=alt.Scale(domainMin=0)),
        color=alt.Color("Bad rate:N", scale=alt.Scale(domain=list(names.values()), range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Bad rate:N", title="Series"), alt.Tooltip("rate:Q", format=".1%", title="Bad rate"),
                 alt.Tooltip("lowest_score:Q", title="From score"),
                 alt.Tooltip("highest_score:Q", title="To score"), alt.Tooltip("loans:Q", format=",")])
    return styled(base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=70, opacity=1))


def styled(chart, height=320):
    return (chart.properties(height=height, background="#ffffff", padding={side: 12 for side in ("top", "left", "right", "bottom")})
            .configure_axis(labelColor=INK, titleColor=INK, gridColor=GRID, domainColor="#c2c2c2",
                            tickColor="#c2c2c2", titleFontWeight="normal", labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=INK, labelFontSize=12).configure_view(strokeWidth=0))


def page_validation(root, read_csv):
    st.title("Validation results")
    years = {"2015 (final test)": "final_test", "2014 (used to choose the cut-off)": "validation"}
    year = st.segmented_control("Loans issued in", list(years), default=list(years)[0], required=True)
    folder = root / "reports" / "validation" / years[year]
    models, limits, bands, cutoffs, segments = (
        read_csv(folder / f"{name}.csv")
        for name in ("models", "limits", "score_bands", "cutoffs", "segments"))
    card = models.iloc[0]

    columns = st.columns(4)
    columns[0].metric("AUC", f"{card.auc:.3f}", help=f"95% interval {card.auc_low:.3f} to {card.auc_high:.3f}")
    columns[1].metric("Gini", f"{card.gini:.3f}")
    columns[2].metric("KS", f"{card.ks:.3f}")
    columns[3].metric("Predicted / observed", f"{limits.value.iloc[0]:.2f}")

    st.subheader("Were the probabilities right?")
    st.altair_chart(band_chart(bands), width="stretch")
    if years[year] == "final_test":
        st.markdown("More loans went bad than predicted in every band. **The order of the bands is "
                    "right, the level is not.** The overall 2015 bad rate was already known before "
                    "this test. The ranking and the results by band and group were new.")
    else:
        st.markdown("The overall 2014 bad rate was already known when the limits were set, so that check "
                    "was not blind.")
    left, right = st.columns(2)
    with left:
        st.subheader("Limits set before the test")
        st.dataframe(limits.assign(result=limits.result.map(RESULT), check=limits.check.str[0].str.upper() + limits.check.str[1:]),
                     hide_index=True, width="stretch", column_config={
                         "check": "Check", "result": "Result",
                         "value": st.column_config.NumberColumn("Value", format="%.2g")})
    with right:
        st.subheader("Models compared")
        st.dataframe(models[["model", "auc", "gini", "ks"]], hide_index=True, width="stretch",
                     column_config={"model": "Model"} | {
                         name: st.column_config.NumberColumn(name.upper() if name != "gini" else "Gini",
                                                             format="%.3f") for name in ("auc", "gini", "ks")})
        st.caption("The challenger's gain is below the 0.02 AUC this project required to give up a "
                   "model that is easier to explain.")

    st.subheader("What a cut-off would do")
    policy = pd.read_json(root / "models" / "policy.json", typ="series")
    cutoff = st.select_slider("Cut-off score", cutoffs.cutoff.tolist(), int(policy.cutoff))
    row = cutoffs.set_index("cutoff").loc[cutoff]
    columns = st.columns(4)
    columns[0].metric("Loans approved", f"{row.approval_rate:.1%}")
    columns[1].metric("Bad rate if approved", f"{row.bad_rate_approved:.1%}",
                      help=f"All loans: {card.observed_bad_rate:.1%}")
    columns[2].metric("Bad loans avoided", f"{row.bad_loans_avoided:.1%}")
    columns[3].metric("Good loans declined", f"{row.good_loans_declined:.1%}")
    st.dataframe(pd.DataFrame({
        "Assumed yearly cost": ["3% (funding only)", "5% (funding and running costs)",
                                "7% (with a 2% target return)"],
        "Net result of approved loans (USD million)": [row[f"net_result_musd_cost_{c}%"] for c in (3, 5, 7)]}),
        hide_index=True, width="stretch", column_config={
            "Net result of approved loans (USD million)": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"{policy.cutoff} was chosen on 2014 loans at a yearly cost of 7%. At 5% the same rule gives 470.")
    with st.expander("Results by group of borrowers"):
        st.dataframe(segments[["segment", "group", "loans", "observed_bad_rate", "predicted_over_observed",
                               "auc", "flag"]], hide_index=True, width="stretch", column_config={
            "segment": "Variable", "group": "Group", "loans": st.column_config.NumberColumn("Loans", format="localized"),
            "observed_bad_rate": st.column_config.NumberColumn("Observed bad rate", format="percent"),
            "predicted_over_observed": st.column_config.NumberColumn("Predicted / observed", format="%.2f"),
            "auc": st.column_config.NumberColumn("AUC", format="%.3f"), "flag": "Flagged"})


def page_expected_loss(root, read_csv):
    st.title("Expected loss of one loan")
    st.markdown("Expected loss = chance of default × balance at that time × share lost, in today's "
                "money. The stages follow the idea of IFRS 9.")
    caveat("<strong>Teaching example, not an IFRS 9 model.</strong> It has no economic scenarios and "
           "uses a fixed loss rate.")
    columns = st.columns(3)
    loan = columns[0].number_input("Loan amount (USD)", 1000, 35_000, 12_000, 500)
    rate = columns[1].number_input("Yearly interest rate (%)", 0.0, 40.0, 13.0, 0.5, format="%.1f")
    probability = columns[2].number_input("Chance of ever going bad, on day one (%)", 0.5, 90.0, 12.5, 0.5,
                                          format="%.1f", help="For example, from Score an applicant.")
    made = columns[0].slider("Payments made so far (of 36)", 0, 35, 6)
    days = columns[1].slider("Days past due", 0, 120, 0, 5)
    ratio = columns[2].slider("Risk now compared with day one", 0.5, 5.0, 1.0, 0.1, format="%.1fx")
    late_chance = 100 * ecl.LATE_DEFAULT_CHANCE
    if ecl.STAGE_2_DAYS < days < ecl.STAGE_3_DAYS:
        late_chance = st.number_input(
            "Chance that a loan this late defaults (%): an assumption", 0.0, 100.0, late_chance, 5.0,
            format="%.0f", help="The data has no history of late payments. A lender would use its own records.")
    timing = ecl.loan_timing(read_csv(root / "reports" / "sql" / "loan_timing.csv"))
    result = ecl.expected_credit_loss(loan, rate, probability / 100, made, timing, days, ratio, late_chance / 100)

    st.divider()
    why = {1: "No large rise in risk: count defaults in the next 12 months.",
           2: "Risk has risen a lot, or payment is more than 30 days late: count all remaining defaults.",
           3: "90 days late or more: treat as already in default."}[result["stage"]]
    columns = st.columns(4)
    columns[0].metric("Stage", result["stage"])
    columns[1].metric("Expected loss (USD)", f"{result['expected_credit_loss']:,.0f}")
    columns[2].metric("Balance now (USD)", f"{result['balance']:,.0f}")
    columns[3].metric("Expected loss / balance", f"{result['expected_credit_loss'] / result['balance']:.1%}")
    st.markdown(f"**Stage {result['stage']}.** {why}")
    if result["capped"]:
        st.markdown("The remaining risk is held at 100%, because it cannot be higher.")

    left, right = st.columns(2)
    with left:
        st.subheader("The three stages for this loan")
        st.dataframe(pd.DataFrame({
            "Stage": ["1: next 12 months", "2: remaining life", "3: in default"],
            "Chance of default": [result["chance_12_months"], result["chance_lifetime"], 1.0],
            "Expected loss (USD)": [result["loss_12_months"], result["loss_lifetime"], result["loss_if_defaulted"]]}),
            hide_index=True, width="stretch", column_config={
                "Chance of default": st.column_config.NumberColumn(format="percent"),
                "Expected loss (USD)": st.column_config.NumberColumn(format="%.0f")})
        st.caption(f"Share lost at default: {ecl.LOSS_GIVEN_DEFAULT:.1%} of the unpaid principal, observed on "
                   "charged-off loans from 2011 to 2013.")
    with right:
        st.subheader("Expected loss by month of default")
        if result["late"] or result["stage"] == 3:
            st.markdown("Not shown: the loan is close to default or already there.")
            by_month = result["by_month"].iloc[:0]
        else:
            by_month = result["by_month"]
        chart = alt.Chart(by_month).mark_bar(color=BLUE, cornerRadiusEnd=2).encode(
            x=alt.X("months_ahead:O", title="Months from now",
                    axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("expected_loss:Q", title="USD", axis=alt.Axis(tickCount=4)),
            tooltip=[alt.Tooltip("months_ahead:O", title="Months from now"),
                     alt.Tooltip("expected_loss:Q", format=",.2f", title="Expected loss (USD)"),
                     alt.Tooltip("chance_of_default:Q", format=".2%", title="Chance of default")])
        if len(by_month):
            st.altair_chart(styled(chart, 230), width="stretch")
    with st.expander("Assumptions"):
        st.markdown(
            "- **Default:** the data records charge-offs, not arrears. 90 days late stands in for "
            "charge-off, so loans that recover after 90 days are not counted.\n"
            "- **Timing:** from loans issued in 2011 to 2013. Loans repaid early are taken out as time "
            "passes. Risk changes after day one only if you move the slider.\n"
            "- **Late loans:** the data cannot show how many default. For 31 to 89 days late the chance is "
            "an input you can change. Up to 30 days late, the risk is not raised, so it is too low.\n"
            "- **Share lost:** leaves out missed interest, and later recoveries are not discounted. Both "
            "make the loss slightly too low.\n"
            "- **Stages:** more than 30 days late (stage 2) and 90 days late (stage 3) are IFRS 9 presumptions a "
            f"lender can rebut. Risk at {ecl.STAGE_2_RISK_RATIO:.0f} times day one is this project's own rule.\n"
            "- **Probability:** the scorecard's probabilities were too low in 2015, so losses based on them would be too low.")


def page_irish_rules(root, read_csv):
    st.title("Irish mortgage rules")
    st.markdown("Compares a mortgage with the Central Bank of Ireland's limits on loan-to-income and "
                "loan-to-value.")
    caveat("<strong>Rules only.</strong> This page does not predict default and does not use the US "
           "scorecard. It is not financial advice, and a lender applies its own checks as well.")
    columns = st.columns(2)
    buyer = columns[0].selectbox("Borrower", list(irish.BUYERS), help=irish.FIRST_TIME_BUYER,
                                 format_func=lambda b: irish.BUYERS[b].label)
    loan_type = columns[1].selectbox("Type of loan", irish.loan_types_for(buyer), format_func=lambda t: irish.LOAN_TYPES[t][0])
    columns = st.columns(3)
    income = columns[0].number_input("Gross yearly income, all borrowers (€)", 1000, 5_000_000, 90_000, 1000)
    value = columns[1].number_input("Value of the current home (€)" if loan_type == "bridging"
                                    else "Property value (€)", 10_000, 20_000_000, 400_000, 5000,
                                    help="For a purchase: the price, or the market value if lower.")
    loan = columns[2].number_input("Loan (€)", 1000, 20_000_000, 340_000, 5000)
    result = irish.check_limits(buyer, income, loan, value, loan_type)

    st.divider()
    columns = st.columns(3)
    ratio, limit = result["loan_to_income"]["ratio"], result["loan_to_income"]["limit"]
    columns[0].metric("Loan-to-income", f"{ratio:.2f}x")
    columns[0].markdown(verdict(result["loan_to_income"], f"{limit:g}x" if limit else ""))
    ratio, limit = result["loan_to_value"]["ratio"], result["loan_to_value"]["limit"]
    columns[1].metric("Loan-to-value", f"{ratio:.1%}")
    columns[1].markdown(verdict(result["loan_to_value"], f"{limit:.0%}" if limit else ""))
    highest = result["highest_loan"]
    columns[2].metric("Highest loan within the limits", "Exempt" if highest is None else f"€{highest:,.0f}")
    if loan_type == "switcher":
        st.markdown("Exempt only if the new loan is no larger than the amount still owed on the same property, "
                    "apart from fees. Refinancing a principal home bridging loan is not exempt.")
    if not result["within_limits"]:
        st.markdown(f"Above a limit does not always mean refused: up to {result['allowance']:.0%} of a "
                    f"lender's lending to this type of borrower may be above the limits.")

    st.subheader("Repayments")
    st.caption("Not part of the Central Bank limits. The rate, the rise and the guide figures are this "
               "project's own assumptions.")
    if loan_type in ("bridging", "lifetime"):
        st.markdown("This type of loan is not repaid in level monthly payments, so none are shown.")
    else:
        repayment_section(buyer, income, loan)
    st.markdown(f"Limits checked on {irish.CHECKED_ON}: "
                + ", ".join(f"[{name}]({link})" for name, link in irish.SOURCES.items()))


def verdict(check, limit):
    if check["limit"] is None:
        return "No limit applies"
    return f"✅ Within the limit of {limit}" if check["within"] else f"⛔ Above the limit of {limit}"


def repayment_section(buyer, income, loan):
    guide = irish.OWN_ASSUMPTIONS
    columns = st.columns(4)
    rate = columns[0].number_input("Yearly interest rate (%)", 0.0, 20.0, 4.0, 0.1, format="%.1f")
    years = columns[1].number_input("Term (years)", 1, 40, 30)
    rise = columns[2].number_input("Rise in the rate to test (points)", 0.0, 10.0, guide["stress_points"], 0.5,
                                   format="%.1f")
    rental = buyer == "buy_to_let"
    other = columns[3].number_input("Monthly rent (€)" if rental else "Other monthly debt payments (€)",
                                    0, 100_000, 2000 if rental else 0, 50)
    result = irish.affordability(income, loan, rate, years, 0 if rental else other, rise)
    table = pd.DataFrame({"": [f"At {rate:.1f}%", f"At {rate + rise:.1f}%"],
                          "Monthly repayment": [result["repayment"], result["stressed_repayment"]]})
    if rental:
        table["Rent / repayment"] = [irish.rent_cover(other, r) for r in table["Monthly repayment"]]
        note, shape = f"Guide: rent of at least {guide['rent_cover']:g} times the repayment.", "%.2f"
    else:
        table["Debt payments / gross income"] = [result["share"], result["stressed_share"]]
        note, shape = f"Guide: no more than {guide['repayment_share']:.0%} of gross income.", "percent"
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Monthly repayment": st.column_config.NumberColumn(format="euro"),
        table.columns[2]: st.column_config.NumberColumn(format=shape)})
    st.caption(note)


PAGES = {
    "Overview": page_overview,
    "Score an applicant": page_score,
    "Validation results": page_validation,
    "Expected loss of one loan": page_expected_loss,
    "Irish mortgage rules": page_irish_rules,
}
