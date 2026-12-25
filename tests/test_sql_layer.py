"""SQL logic checked on tiny files whose answers are worked out by hand."""
import csv
import os
import shutil
from datetime import date

import duckdb
import pytest

import sql_layer

DEFAULTS = {
    "issue_d": "Jan-2015", "loan_status": "Fully Paid", "term": " 36 months",
    "application_type": "Individual", "policy_code": "1.0",
    "loan_amnt": "10000", "funded_amnt": "10000", "purpose": "car",
    "home_ownership": "RENT", "emp_length": "10+ years", "annual_inc": "50000",
    "verification_status": "Verified", "dti": "15", "addr_state": "CA",
    "fico_range_low": "700", "fico_range_high": "704", "earliest_cr_line": "Jan-2005",
    "int_rate": "12", "installment": "332.14", "grade": "B", "sub_grade": "B2",
    "last_pymnt_d": "Jan-2018", "out_prncp": "0", "total_pymnt": "11957",
    "total_rec_prncp": "10000", "total_rec_int": "1957",
    "recoveries": "0", "collection_recovery_fee": "0",
}
# Sets the snapshot to March 2019 in every small file.
SNAPSHOT_LOAN = {"id": "900", "issue_d": "Jan-2018", "loan_status": "Current",
                 "last_pymnt_d": "Mar-2019", "out_prncp": "6000", "total_rec_prncp": "4000"}
LOANS = [
    {"id": "1"},
    # Bad after paying to month 4: proxy bad month = 4 + 6 = 10.
    # Net loss = 10000 - 1000 - (500 - 90) = 8590
    {"id": "2", "loan_status": "Charged Off", "last_pymnt_d": "May-2015",
     "total_rec_prncp": "1000", "recoveries": "500", "collection_recovery_fee": "90"},
    # Never paid: proxy bad month = 6. Net loss = 5000
    {"id": "3", "loan_status": "Charged Off", "funded_amnt": "5000", "last_pymnt_d": "",
     "total_rec_prncp": "0"},
    {"id": "4", "home_ownership": "ANY", "dti": "999", "emp_length": "< 1 year"},
    {"id": "5", "issue_d": "Jan-2018", "loan_status": "Default", "last_pymnt_d": "Oct-2018",
     "out_prncp": "3000", "total_rec_prncp": "7000", "dti": "-1", "int_rate": "20"},
    {"id": "6", "issue_d": "Jan-2018", "loan_status": "Late (31-120 days)",
     "last_pymnt_d": "Dec-2018", "out_prncp": "2000", "total_rec_prncp": "8000"},
    {"id": "7", "loan_status": "Does not meet the credit policy. Status:Charged Off",
     "last_pymnt_d": "Jan-2016", "total_rec_prncp": "10000"},
    {"id": "8", "issue_d": "Jan-2018", "loan_status": "In Grace Period",
     "last_pymnt_d": "Feb-2019", "out_prncp": "1000", "total_rec_prncp": "9000"},
    # Last payment Mar 2018 (month 38), so the proxy is month 44, after the 36-month term.
    {"id": "9", "loan_status": "Charged Off", "last_pymnt_d": "Mar-2018",
     "total_rec_prncp": "9500"},
    SNAPSHOT_LOAN,
    {"id": "Total amount funded in policy code 1: 60000"},
]


def raw_columns():
    """Column names that 01_load_raw.sql selects, in order."""
    text = (sql_layer.SQL_DIR / "01_load_raw.sql").read_text(encoding="utf-8")
    body = text[text.index("SELECT") + 6:text.index("FROM read_csv")]
    lines = [line for line in body.splitlines() if not line.strip().startswith("--")]
    return [name.strip() for name in " ".join(lines).split(",")]


def write_csv(path, loans):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, raw_columns())
        writer.writeheader()
        for loan in loans:
            # A footer row has only the id, as in the real file.
            is_footer = not loan["id"].isdigit()
            writer.writerow(loan if is_footer else DEFAULTS | loan)


@pytest.fixture(scope="module")
def make_con(tmp_path_factory):
    """Return a function that builds the whole SQL layer from a list of loans."""
    connections = []

    def make(loans):
        path = tmp_path_factory.mktemp("raw") / "loans.csv"
        write_csv(path, loans)
        connection = duckdb.connect()
        connections.append(connection)
        sql_layer.build(connection, path)
        return connection

    yield make
    for connection in connections:
        connection.close()


@pytest.fixture(scope="module")
def con(make_con):
    return make_con(LOANS)


def one(con, query):
    return con.execute(query).fetchone()


def record(con, query):
    cursor = con.execute(query)
    return dict(zip([column[0] for column in cursor.description], cursor.fetchone()))


# ---- Cleaning ----

def test_footer_rows_are_rejected_not_lost(con):
    assert one(con, "SELECT count(*) FROM loans") == (10,)
    assert one(con, "SELECT count(*) FROM rejected_rows") == (1,)


def test_outcome_groups(con):
    rows = dict(con.execute("SELECT loan_id, outcome FROM loans").fetchall())
    assert rows == {1: "GOOD", 2: "BAD", 3: "BAD", 4: "GOOD", 5: "BAD", 6: "INDETERMINATE",
                    7: "BAD", 8: "INDETERMINATE", 9: "BAD", 900: "ACTIVE"}


def test_placeholders_and_categories_are_cleaned(con):
    assert con.execute("SELECT loan_id FROM loans WHERE dti IS NULL ORDER BY 1").fetchall() == [(4,), (5,)]
    assert one(con, "SELECT home_ownership, emp_length_years FROM loans WHERE loan_id = 4") == ("OTHER", 0)


def test_net_loss_includes_recoveries_after_fees(con):
    rows = dict(con.execute("SELECT loan_id, net_principal_loss FROM loan_outcome").fetchall())
    assert rows == {1: 0, 2: 8590, 3: 5000, 4: 0, 5: 3000, 6: 0, 7: 0, 8: 0, 9: 500, 900: 0}


# Every raw value below is different, so a swapped or rescaled column is caught.
DISTINCT_RAW = {
    "id": "77", "issue_d": "Mar-2013", "term": " 60 months", "loan_status": "Charged Off",
    "loan_amnt": "10100", "funded_amnt": "10050", "purpose": "medical",
    "home_ownership": "MORTGAGE", "emp_length": "3 years", "annual_inc": "61000",
    "annual_inc_joint": "93000", "verification_status": "Source Verified",
    "dti": "17.5", "dti_joint": "12.5", "addr_state": "NY",
    "fico_range_low": "685", "fico_range_high": "689", "earliest_cr_line": "Jan-2001",
    "delinq_2yrs": "1", "inq_last_6mths": "2", "mths_since_last_delinq": "21",
    "mths_since_last_record": "88", "open_acc": "11", "total_acc": "25", "pub_rec": "4",
    "pub_rec_bankruptcies": "3", "revol_bal": "7700", "revol_util": "41.5", "bc_util": "52.5",
    "mort_acc": "5", "acc_open_past_24mths": "6", "avg_cur_bal": "8800",
    "tot_cur_bal": "97000", "tot_hi_cred_lim": "150000", "percent_bc_gt_75": "33.3",
    "mo_sin_old_rev_tl_op": "140", "mths_since_recent_inq": "9",
    "int_rate": "14.5", "installment": "236.45", "grade": "C", "sub_grade": "C4",
    "last_pymnt_d": "Mar-2015", "out_prncp": "0", "total_pymnt": "5700",
    "total_rec_prncp": "3050", "total_rec_int": "2400", "recoveries": "250",
    "collection_recovery_fee": "45",
}
APPLICATION = {
    "loan_id": 77, "issue_month": date(2013, 3, 1), "issue_year": 2013, "term_months": 60,
    "application_type": "Individual", "loan_amnt": 10100, "purpose": "medical",
    "home_ownership": "MORTGAGE", "emp_length_years": 3, "annual_inc_combined": 61000,
    "verification_status": "Source Verified", "dti_combined": 17.5, "addr_state": "NY",
    "fico_low": 685, "fico_high": 689, "credit_history_months": 146,
    "delinq_2yrs": 1, "inq_last_6mths": 2, "mths_since_last_delinq": 21,
    "mths_since_last_record": 88, "open_acc": 11, "total_acc": 25, "pub_rec": 4,
    "pub_rec_bankruptcies": 3, "revol_bal": 7700, "revol_util": 41.5, "bc_util": 52.5,
    "mort_acc": 5, "acc_open_past_24mths": 6, "avg_cur_bal": 8800, "tot_cur_bal": 97000,
    "tot_hi_cred_lim": 150000, "percent_bc_gt_75": 33.3, "mo_sin_old_rev_tl_op": 140,
    "mths_since_recent_inq": 9,
}


@pytest.fixture(scope="module")
def distinct_con(make_con):
    return make_con([DISTINCT_RAW, SNAPSHOT_LOAN,
                     DISTINCT_RAW | {"id": "78", "application_type": "Joint App"}])


def test_application_view_is_exactly_the_allowed_inputs(distinct_con):
    """Any added, renamed, swapped or rescaled column fails here, so an outcome cannot slip in."""
    assert record(distinct_con, "SELECT * FROM loan_application WHERE loan_id = 77") == APPLICATION


def test_lender_and_outcome_views(distinct_con):
    assert record(distinct_con, "SELECT * FROM loan_lender_assessment WHERE loan_id = 77") == {
        "loan_id": 77, "int_rate": 14.5, "installment": 236.45, "grade": "C", "sub_grade": "C4"}
    assert record(distinct_con, "SELECT * FROM loan_outcome WHERE loan_id = 77") == {
        "loan_id": 77, "loan_status": "Charged Off", "outcome": "BAD",
        "is_policy_exception": False, "is_matured": True, "months_on_book_max": 72,
        "last_payment_month": date(2015, 3, 1), "funded_amnt": 10050,
        "outstanding_principal": 0, "principal_received": 3050, "interest_received": 2400,
        "recoveries": 250, "recovery_fee": 45,
        "net_principal_loss": 10050 - 3050 - (250 - 45)}


def test_joint_applications_use_combined_income_and_dti(distinct_con):
    assert one(distinct_con, "SELECT annual_inc_combined, dti_combined FROM loan_application "
                             "WHERE loan_id = 78") == (93000, 12.5)


def test_every_known_status_has_the_right_outcome(make_con):
    expected = {
        "Fully Paid": "GOOD", "Charged Off": "BAD", "Default": "BAD", "Current": "ACTIVE",
        "In Grace Period": "INDETERMINATE", "Late (16-30 days)": "INDETERMINATE",
        "Late (31-120 days)": "INDETERMINATE",
        "Does not meet the credit policy. Status:Fully Paid": "GOOD",
        "Does not meet the credit policy. Status:Charged Off": "BAD",
    }
    con = make_con([{"id": str(i), "loan_status": s} for i, s in enumerate(expected)])
    assert dict(con.execute("SELECT loan_status, outcome FROM loans").fetchall()) == expected
    assert one(con, "SELECT count(*) FROM loans WHERE is_policy_exception") == (2,)


def test_missing_values_stay_missing(make_con):
    """An empty field must not turn into 0, which would look like a real answer."""
    optional = [
        "emp_length", "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths", "mths_since_last_delinq",
        "mths_since_last_record", "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies",
        "revol_bal", "revol_util", "bc_util", "mort_acc", "acc_open_past_24mths", "avg_cur_bal",
        "tot_cur_bal", "tot_hi_cred_lim", "percent_bc_gt_75", "mo_sin_old_rev_tl_op",
        "mths_since_recent_inq"]
    con = make_con([{"id": "1"} | dict.fromkeys(optional, "")])
    row = record(con, "SELECT * FROM loan_application")
    renamed = {"emp_length": "emp_length_years", "annual_inc": "annual_inc_combined",
               "dti": "dti_combined"}
    assert {name: row[renamed.get(name, name)] for name in optional} == dict.fromkeys(optional)


def test_unusual_but_real_values_are_kept(make_con):
    con = make_con([
        {"id": "1", "dti": "0", "revol_util": "150", "home_ownership": "OWN"},
        {"id": "2", "dti": "998", "home_ownership": "MORTGAGE"},
        # Recoveries above the unpaid principal: 10000 - 9500 - (800 - 100) = -200
        {"id": "3", "loan_status": "Charged Off", "total_rec_prncp": "9500", "recoveries": "800",
         "collection_recovery_fee": "100"},
    ])
    assert con.execute("SELECT dti, revol_util, home_ownership, net_principal_loss FROM loans "
                       "ORDER BY loan_id").fetchall() == [
        (0, 150, "OWN", 0), (998, None, "MORTGAGE", 0), (15, None, "RENT", -200)]


def test_snapshot_follows_the_latest_payment(make_con):
    con = make_con([{"id": "1", "last_pymnt_d": "Jun-2017"},
                    {"id": "2", "issue_d": "Jan-2018", "last_pymnt_d": ""}])
    assert str(one(con, "SELECT snapshot_month FROM snapshot")[0]) == "2017-06-01"


# ---- Maturity and scorecard sample ----

def test_maturity_boundary_and_samples(make_con):
    """Snapshot March 2019 minus 36 + 6 months = September 2015."""
    con = make_con([
        SNAPSHOT_LOAN,
        {"id": "1", "issue_d": "Dec-2010"},                             # too old
        {"id": "2", "issue_d": "Jan-2011"},
        {"id": "3", "issue_d": "Dec-2013", "loan_status": "Charged Off"},
        {"id": "4", "issue_d": "Jan-2014"},
        {"id": "5", "issue_d": "Sep-2015"},                             # last matured month
        {"id": "6", "issue_d": "Oct-2015"},                             # one month short
        {"id": "7", "issue_d": "Jan-2013", "term": " 60 months"},       # out of scope
        {"id": "8", "issue_d": "Jan-2013", "application_type": "Joint App"},
        {"id": "9", "issue_d": "Jan-2013", "loan_status": "Current"},   # result unknown
        {"id": "10", "issue_d": "Jan-2013",
         "loan_status": "Does not meet the credit policy. Status:Fully Paid"},
        # Bad loans that must stay in: never paid, and in default.
        {"id": "11", "issue_d": "Feb-2013", "loan_status": "Charged Off", "last_pymnt_d": ""},
        {"id": "12", "issue_d": "Feb-2014", "loan_status": "Default", "dti": ""},
        {"id": "13", "issue_d": "Jan-2013", "loan_status": "Late (31-120 days)"},
    ])
    assert str(one(con, "SELECT snapshot_month FROM snapshot")[0]) == "2019-03-01"
    assert con.execute("SELECT loan_id FROM loans WHERE NOT is_matured ORDER BY 1").fetchall() == [
        (6,), (900,)]
    assert con.execute("SELECT * FROM scorecard_sample ORDER BY loan_id").fetchall() == [
        (2, "development", 0), (3, "development", 1), (4, "validation", 0), (5, "final_test", 0),
        (11, "development", 1), (12, "validation", 1)]


# ---- Reports ----

def test_vintage_summary(con):
    # 2015 without policy loan 7: five loans, three bad, 45,000 funded, 14,090 lost.
    assert one(con, "SELECT funded_amount FROM rpt_vintage_summary WHERE issue_year = 2015") == (45000,)
    row = one(con, "SELECT loans, bad_loans, bad_rate_to_date, net_loss_rate_to_date, pct_resolved, "
                   "fully_matured FROM rpt_vintage_summary WHERE issue_year = 2015")
    assert row == (5, 3, 0.6, pytest.approx(14090 / 45000), 1.0, True)
    # 2018: loans 5, 6, 8 and 900; only loan 5 has a result.
    row = one(con, "SELECT loans, bad_loans, pct_resolved, fully_matured "
                   "FROM rpt_vintage_summary WHERE issue_year = 2018")
    assert row == (4, 1, 0.25, False)


def test_matured_curve_ends_at_the_final_bad_count(con):
    rows = con.execute("SELECT mob, cumulative_bad_loans FROM rpt_vintage_curve "
                       "WHERE issue_year = 2015").fetchall()
    curve = dict(rows)
    # Loan 3 at month 6, loan 2 at month 10, loan 9 at month 44.
    assert [curve[m] for m in (0, 5, 6, 9, 10, 43, 44)] == [0, 0, 1, 1, 2, 2, 3]
    assert max(curve) == 44
    assert one(con, "SELECT DISTINCT bad_loans_not_plotted FROM rpt_vintage_curve "
                    "WHERE issue_year = 2015") == (0,)


def test_curve_row_has_every_column_right(con):
    assert record(con, "SELECT * FROM rpt_vintage_curve WHERE issue_year = 2015 AND mob = 10") == {
        "issue_year": 2015, "term_months": 36, "mob": 10, "loans": 5, "new_bad_loans": 1,
        "cumulative_bad_loans": 2, "cumulative_bad_rate": 0.4, "fully_matured": True,
        "bad_loans_not_plotted": 0}
    # January 2018 has 14 months. Loan 5 (paid to month 9, + 6) is capped at 14.
    assert record(con, "SELECT * FROM rpt_vintage_curve WHERE issue_year = 2018 AND mob = 14") == {
        "issue_year": 2018, "term_months": 36, "mob": 14, "loans": 4, "new_bad_loans": 1,
        "cumulative_bad_loans": 1, "cumulative_bad_rate": 0.25, "fully_matured": False,
        "bad_loans_not_plotted": 0}


def test_curve_is_shown_from_exactly_twelve_months(make_con):
    con = make_con([SNAPSHOT_LOAN, {"id": "1", "issue_d": "Mar-2018"}])
    assert one(con, "SELECT max(mob) FROM rpt_vintage_curve WHERE issue_year = 2018") == (12,)


def test_young_curve_stops_early_and_counts_what_it_leaves_out(make_con):
    con = make_con([
        SNAPSHOT_LOAN,
        {"id": "1", "issue_d": "Jan-2017", "loan_status": "Charged Off", "last_pymnt_d": "Mar-2017"},
        # Paid to month 25, so the proxy is capped at the snapshot, month 26.
        {"id": "2", "issue_d": "Jan-2017", "loan_status": "Charged Off", "last_pymnt_d": "Feb-2019"},
        {"id": "3", "issue_d": "Mar-2017", "loan_status": "Current"},   # observed for 24 months
        {"id": "4", "issue_d": "Apr-2018", "loan_status": "Charged Off", "last_pymnt_d": ""},
    ])
    assert one(con, "SELECT max(mob), max(cumulative_bad_loans), max(bad_loans_not_plotted) "
                    "FROM rpt_vintage_curve WHERE issue_year = 2017") == (24, 1, 1)
    # April 2018 leaves 11 months, below the minimum of 12.
    assert one(con, "SELECT count(*) FROM rpt_vintage_curve WHERE issue_year = 2018") == (0,)


def test_proxy_month_is_never_after_the_snapshot(make_con):
    # Granted Sep 2015 and matured; paid to Jan 2019 (month 40). 40 + 6 is capped at 42.
    con = make_con([SNAPSHOT_LOAN, {"id": "1", "issue_d": "Sep-2015", "loan_status": "Charged Off",
                                    "last_pymnt_d": "Jan-2019"}])
    assert one(con, "SELECT max(mob) FROM rpt_vintage_curve WHERE issue_year = 2015") == (42,)


def test_segments_use_development_loans_and_correct_band_edges(make_con):
    dev = {"issue_d": "Jan-2013", "last_pymnt_d": "Jan-2016"}
    con = make_con([
        SNAPSHOT_LOAN,
        dev | {"id": "1", "fico_range_low": "675", "fico_range_high": "680", "dti": "9.99",
               "annual_inc": "39999", "loan_status": "Charged Off"},
        dev | {"id": "2", "fico_range_low": "680", "fico_range_high": "684", "dti": "10",
               "annual_inc": "40000"},
        dev | {"id": "3", "fico_range_low": "740", "fico_range_high": "744", "dti": "20",
               "annual_inc": "60000", "grade": "A"},
        dev | {"id": "4", "fico_range_low": "720", "fico_range_high": "724", "dti": "30",
               "annual_inc": "90000"},
        {"id": "5", "issue_d": "Jan-2014", "loan_status": "Charged Off"},   # validation
        {"id": "6", "issue_d": "Jan-2015", "loan_status": "Charged Off"},   # final test
    ])
    rows = con.execute("SELECT dimension, segment, loans, bad_loans FROM rpt_default_rate_by_segment "
                       "WHERE dimension IN ('fico_band', 'dti_band', 'income_band') ORDER BY 1, 2").fetchall()
    assert rows == [
        ("dti_band", "00-10", 1, 1), ("dti_band", "10-20", 1, 0),
        ("dti_band", "20-30", 1, 0), ("dti_band", "30+", 1, 0),
        ("fico_band", "660-679", 1, 1), ("fico_band", "680-699", 1, 0),
        ("fico_band", "720-739", 1, 0), ("fico_band", "740+", 1, 0),
        ("income_band", "1: under 40k", 1, 1), ("income_band", "2: 40-60k", 1, 0),
        ("income_band", "3: 60-90k", 1, 0), ("income_band", "4: 90k+", 1, 0)]
    # Grade B: one bad in three; portfolio: one in four. Relative risk = (1/3) / (1/4).
    assert one(con, "SELECT bad_rate, share_of_loans, relative_risk FROM rpt_default_rate_by_segment "
                    "WHERE dimension = 'lendingclub_grade' AND segment = 'B'") == (
        pytest.approx(1 / 3), 0.75, pytest.approx(4 / 3))


def test_each_segment_uses_its_own_column(make_con):
    con = make_con([
        SNAPSHOT_LOAN,
        {"id": "1", "issue_d": "Jan-2013", "grade": "D", "purpose": "wedding", "home_ownership": "OWN",
         "verification_status": "Not Verified", "fico_range_low": "700", "dti": "", "annual_inc": ""},
        {"id": "2", "issue_d": "Jan-2013", "grade": "E", "purpose": "house", "home_ownership": "RENT",
         "verification_status": "Verified", "fico_range_low": "655", "dti": "5"},
    ])
    rows = con.execute("SELECT dimension, segment FROM rpt_default_rate_by_segment").fetchall()
    assert sorted(rows) == [
        ("dti_band", "00-10"), ("dti_band", "missing"),
        ("fico_band", "700-719"), ("fico_band", "below 660"),
        ("home_ownership", "OWN"), ("home_ownership", "RENT"),
        ("income_band", "2: 40-60k"), ("income_band", "missing"),
        ("lendingclub_grade", "D"), ("lendingclub_grade", "E"),
        ("purpose", "house"), ("purpose", "wedding"),
        ("verification_status", "Not Verified"), ("verification_status", "Verified")]


def test_portfolio_by_grade_uses_outstanding_balances(con):
    # Owed: loan 5 3000 at 20% (default), 6 2000 (late), 8 1000 (grace), 900 6000; rest at 12%.
    assert record(con, "SELECT * FROM rpt_portfolio_by_grade") == {
        "grade": "B", "loans_ever": 10, "funded_amount_ever": 95000,
        "outstanding_principal": 12000,
        "outstanding_weighted_interest_rate": 14,
        "grace_period_share_of_outstanding": pytest.approx(1 / 12),
        "late_or_default_share_of_outstanding": pytest.approx(5 / 12)}


def test_portfolio_by_status(con):
    row = one(con, "SELECT loans, share_of_loans, funded_amount, outstanding_principal "
                   "FROM rpt_portfolio_by_status WHERE loan_status = 'Charged Off'")
    assert row == (3, 0.3, 25000, 0)


def test_missing_values_by_quarter(make_con):
    con = make_con([SNAPSHOT_LOAN | {"tot_cur_bal": "1"},
                    {"id": "1", "issue_d": "Jan-2012"},
                    {"id": "2", "issue_d": "Mar-2012", "tot_cur_bal": "5"},
                    {"id": "3", "issue_d": "Apr-2012"},
                    {"id": "4", "issue_d": "Jan-2012", "application_type": "Joint App"},
                    {"id": "5", "issue_d": "Jan-2012", "term": " 60 months"}])
    assert con.execute("SELECT issue_quarter::VARCHAR, loans, missing_share FROM rpt_missing_by_quarter "
                       "WHERE field = 'tot_cur_bal' ORDER BY 1").fetchall() == [
        ("2012-01-01", 2, 0.5), ("2012-04-01", 1, 1.0), ("2018-01-01", 1, 0.0)]
    fields = {row[0] for row in con.execute("SELECT field FROM rpt_missing_by_quarter").fetchall()}
    assert fields == {
        "emp_length_years", "annual_inc_combined", "dti_combined", "open_acc", "pub_rec_bankruptcies",
        "revol_util", "bc_util", "mort_acc", "acc_open_past_24mths", "avg_cur_bal", "tot_cur_bal",
        "tot_hi_cred_lim", "percent_bc_gt_75", "mo_sin_old_rev_tl_op", "mths_since_recent_inq",
        "mths_since_last_delinq", "mths_since_last_record"}


def test_information_counts(make_con):
    con = make_con([
        {"id": "1", "annual_inc": "0", "revol_util": "100"},
        {"id": "2", "annual_inc": "", "revol_util": "101", "emp_length": ""},
        {"id": "3", "dti": "999", "application_type": "Joint App", "dti_joint": "10"},
        {"id": "4", "application_type": "Joint App", "dti_joint": "12"},
        {"id": "5", "loan_status": "Charged Off", "last_pymnt_d": ""},
        {"id": "6", "loan_status": "Does not meet the credit policy. Status:Fully Paid"},
    ])
    assert dict(con.execute("SELECT check_name, fail_rows FROM rpt_data_quality "
                            "WHERE severity = 'INFO'").fetchall()) == {
        "annual income missing or zero": 2, "dti missing or placeholder (-1, 999)": 1,
        "revolving utilisation above 100%": 1, "employment length missing": 1,
        "bad loans with no payment date": 1, "loans outside the credit policy": 1,
        "joint applications": 2}


# ---- Build safety ----

@pytest.mark.parametrize("bad_row, check", [
    ({"id": "1"}, "duplicate loan ids"),
    ({"id": "9", "issue_d": ""}, "missing issue month"),
    ({"id": "9", "term": " 48 months"}, "term is not"),
    ({"id": "9", "loan_status": "Something new"}, "not mapped"),
    ({"id": "9", "funded_amnt": "0"}, "not positive"),
])
def test_build_stops_on_bad_data(tmp_path, bad_row, check):
    path = tmp_path / "bad.csv"
    write_csv(path, [{"id": "1"}, bad_row])
    with duckdb.connect() as connection, pytest.raises(ValueError, match=check):
        sql_layer.build(connection, path)


def test_lost_rows_are_detected(make_con):
    con = make_con([{"id": "1"}, {"id": "2"}])
    con.execute("DELETE FROM loans WHERE loan_id = 2")
    sql_layer.run_script(con, "03_data_quality.sql")
    assert one(con, "SELECT severity, fail_rows FROM rpt_data_quality "
                    "WHERE check_name = 'raw rows neither loaded nor rejected'") == ("BLOCKER", 1)


def test_changed_file_or_load_script_forces_a_reload(tmp_path, monkeypatch):
    path = tmp_path / "loans.csv"
    write_csv(path, [{"id": "1"}])
    with duckdb.connect() as connection:
        sql_layer.build(connection, path)
        assert sql_layer.raw_is_current(connection, path)
        write_csv(path, [{"id": "1"}, {"id": "2"}])
        sql_layer.build(connection, path)
        assert one(connection, "SELECT count(*) FROM loans") == (2,)

        copy = tmp_path / "sql"
        copy.mkdir()
        script = (sql_layer.SQL_DIR / sql_layer.LOAD_SCRIPT).read_text(encoding="utf-8")
        (copy / sql_layer.LOAD_SCRIPT).write_text(script + "-- edited", encoding="utf-8")
        monkeypatch.setattr(sql_layer, "SQL_DIR", copy)
        assert not sql_layer.raw_is_current(connection, path)


def test_file_with_same_size_but_new_time_is_loaded_again(tmp_path):
    path = tmp_path / "loans.csv"
    write_csv(path, [{"id": "1"}])
    with duckdb.connect() as connection:
        sql_layer.build(connection, path)
        os.utime(path, ns=(0, path.stat().st_mtime_ns + 10**9))
        assert not sql_layer.raw_is_current(connection, path)


def test_damaged_row_stops_the_load(tmp_path):
    path = tmp_path / "loans.csv"
    write_csv(path, [{"id": "1"}])
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("2" + "," * (len(raw_columns()) + 5) + "extra\n")
    with duckdb.connect() as connection, pytest.raises(duckdb.Error):
        sql_layer.build(connection, path)


def test_negative_check_result_also_stops_the_build(tmp_path, monkeypatch):
    """More loans than raw rows gives a negative difference, which is just as wrong."""
    copy = tmp_path / "sql"
    shutil.copytree(sql_layer.SQL_DIR, copy)
    (copy / "99_extra.sql").write_text(
        "UPDATE rpt_data_quality SET fail_rows = -1 WHERE check_no = 2", encoding="utf-8")
    monkeypatch.setattr(sql_layer, "SQL_DIR", copy)
    path = tmp_path / "loans.csv"
    write_csv(path, [{"id": "1"}])
    with duckdb.connect() as connection, pytest.raises(ValueError, match="neither loaded"):
        sql_layer.build(connection, path)


# ---- Command line ----

@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point the runner at an empty folder."""
    monkeypatch.setattr(sql_layer, "RAW", tmp_path / "loans.csv")
    monkeypatch.setattr(sql_layer, "DB", tmp_path / "test.duckdb")
    monkeypatch.setattr(sql_layer, "REPORT_DIR", tmp_path / "reports")
    return tmp_path


def run(monkeypatch, *arguments):
    monkeypatch.setattr("sys.argv", ["sql_layer.py", *arguments])
    sql_layer.main()


def test_runner_exports_every_report_exactly(project, monkeypatch):
    write_csv(sql_layer.RAW, LOANS)
    run(monkeypatch)
    names = ["data_quality", "default_rate_by_segment", "loan_timing", "missing_by_quarter", "portfolio_by_grade",
             "portfolio_by_status", "vintage_curve", "vintage_summary"]
    assert sorted(path.stem for path in sql_layer.REPORT_DIR.iterdir()) == names
    with duckdb.connect(str(sql_layer.DB), read_only=True) as connection:
        for name in names:
            table = connection.execute(f"SELECT * FROM rpt_{name}")
            header = [column[0] for column in table.description]
            with open(sql_layer.REPORT_DIR / f"{name}.csv", newline="", encoding="utf-8") as handle:
                lines = list(csv.reader(handle))
            assert lines[0] == header
            assert len(lines) - 1 == len(table.fetchall())


def test_reload_option_reads_the_file_again(project, monkeypatch):
    write_csv(sql_layer.RAW, [{"id": "1"}, {"id": "2"}])
    run(monkeypatch)
    with duckdb.connect(str(sql_layer.DB)) as connection:
        connection.execute("DELETE FROM raw_loans WHERE id = '2'")
    for arguments, expected in (((), 1), (("--reload",), 2)):
        run(monkeypatch, *arguments)
        with duckdb.connect(str(sql_layer.DB), read_only=True) as connection:
            assert one(connection, "SELECT count(*) FROM loans") == (expected,)


def test_runner_without_raw_file_leaves_no_database(project, monkeypatch):
    with pytest.raises(SystemExit, match="Raw data not found"):
        run(monkeypatch)
    assert not sql_layer.DB.exists()
