"""Reconcile the real database. Skipped where the 1.7 GB file has not been loaded."""
import duckdb
import pytest

import sql_layer

PANDAS_FILE = sql_layer.ROOT / "data" / "processed" / "loans_clean.parquet"

pytestmark = pytest.mark.skipif(not sql_layer.DB.exists(), reason="run src/sql_layer.py first")


@pytest.fixture(scope="module")
def con():
    with duckdb.connect(str(sql_layer.DB), read_only=True) as connection:
        yield connection


def one(con, query):
    return con.execute(query).fetchone()


def test_row_counts(con):
    assert one(con, "SELECT count(*) FROM raw_loans") == (2_260_701,)
    assert one(con, "SELECT count(*) FROM rejected_rows") == (33,)
    assert one(con, "SELECT count(*), count(DISTINCT loan_id) FROM loans") == (2_260_668, 2_260_668)


def test_rejected_rows_are_only_file_notes(con):
    """32 funding totals and one section heading; no loan record is lost."""
    rows = con.execute("""
        SELECT CASE WHEN starts_with(raw_text, 'Total amount funded in policy code')
                    THEN 'total' ELSE raw_text END AS kind, count(*)
        FROM rejected_rows GROUP BY kind""").fetchall()
    assert dict(rows) == {"total": 32, "Loans that do not meet the credit policy": 1}


# loans column -> column written by src/data_prep.py, where the names differ
RENAMED = {
    "fico_low": "fico_range_low", "fico_high": "fico_range_high",
    "principal_received": "total_rec_prncp", "outstanding_principal": "out_prncp",
    "recovery_fee": "collection_recovery_fee",
}
# Columns that the SQL recodes, written again in terms of the raw pandas values
RECODED = {
    "home_ownership": """s.home_ownership = CASE p.home_ownership
        WHEN 'OWN' THEN 'OWN' WHEN 'RENT' THEN 'RENT' WHEN 'MORTGAGE' THEN 'MORTGAGE'
        ELSE 'OTHER' END""",
    "emp_length_years": """s.emp_length_years IS NOT DISTINCT FROM CASE
        WHEN p.emp_length IS NULL THEN NULL WHEN p.emp_length = '< 1 year' THEN 0
        WHEN p.emp_length = '10+ years' THEN 10 ELSE left(p.emp_length, 1)::INTEGER END""",
}
SAME_NAME = """
    loan_status purpose grade sub_grade addr_state verification_status application_type term_months
    loan_amnt funded_amnt int_rate installment annual_inc dti delinq_2yrs inq_last_6mths
    mths_since_last_delinq mths_since_last_record open_acc total_acc pub_rec pub_rec_bankruptcies
    revol_bal revol_util bc_util mort_acc acc_open_past_24mths avg_cur_bal tot_cur_bal
    tot_hi_cred_lim percent_bc_gt_75 mo_sin_old_rev_tl_op mths_since_recent_inq recoveries
""".split()


@pytest.mark.skipif(not PANDAS_FILE.exists(), reason="run src/data_prep.py first")
def test_sql_agrees_with_the_separate_pandas_pipeline(con):
    """Fully Paid, Charged Off and Current loans of 2011-2014 must match on every shared column."""
    con.execute(f"CREATE TEMP VIEW pandas_loans AS SELECT * FROM '{PANDAS_FILE.as_posix()}'")
    types = {name: kind for name, kind, *_ in con.execute("DESCRIBE loans").fetchall()}
    checks = {
        "issue_month": "s.issue_month IS NOT DISTINCT FROM p.issue_d::DATE",
        "last_payment_month": "s.last_payment_month IS NOT DISTINCT FROM p.last_pymnt_d::DATE",
        "earliest_credit_month": "s.earliest_credit_month IS NOT DISTINCT FROM p.earliest_cr_line::DATE",
        "default": "(s.outcome = 'BAD')::INTEGER = p.\"default\"",
    } | RECODED
    for mine, theirs in (RENAMED | {name: name for name in SAME_NAME}).items():
        if types[mine] == "DOUBLE":
            checks[mine] = (f"coalesce(abs(s.{mine} - p.{theirs}) < 1e-6, "
                            f"s.{mine} IS NULL AND p.{theirs} IS NULL)")
        else:
            checks[mine] = f"s.{mine} IS NOT DISTINCT FROM p.{theirs}"
    matches = ", ".join(f'count(*) FILTER ({rule}) AS "{name}"' for name, rule in checks.items())
    cursor = con.execute(f"""
        SELECT count(*) AS joined, count(p.id) AS in_pandas, count(s.loan_id) AS in_sql, {matches}
        FROM pandas_loans p
        FULL JOIN (SELECT * FROM loans WHERE issue_year BETWEEN 2011 AND 2014
                   AND loan_status IN ('Fully Paid', 'Charged Off', 'Current')) s
          ON s.loan_id = p.id::BIGINT""")
    result = dict(zip([column[0] for column in cursor.description], cursor.fetchone()))
    assert {name: n for name, n in result.items() if n != 444_919} == {}


def test_reports_add_up_to_the_loan_table(con):
    loans, bad = one(con, "SELECT count(*), count(*) FILTER (outcome = 'BAD') "
                          "FROM loans WHERE NOT is_policy_exception")
    assert one(con, "SELECT sum(loans), sum(bad_loans) FROM rpt_vintage_summary") == (loans, bad)
    everything = one(con, "SELECT count(*) FROM loans")
    assert one(con, "SELECT sum(loans) FROM rpt_portfolio_by_status") == everything
    assert one(con, "SELECT sum(loans_ever) FROM rpt_portfolio_by_grade") == everything
    development = one(con, "SELECT count(*) FROM scorecard_sample WHERE sample = 'development'")
    assert con.execute("SELECT DISTINCT total FROM (SELECT sum(loans) AS total "
                       "FROM rpt_default_rate_by_segment GROUP BY dimension)").fetchall() == [development]


def test_every_curve_accounts_for_every_bad_loan(con):
    rows = con.execute("""
        SELECT s.fully_matured, s.bad_loans, max(c.cumulative_bad_loans), max(c.bad_loans_not_plotted)
        FROM rpt_vintage_curve c JOIN rpt_vintage_summary s USING (issue_year, term_months)
        GROUP BY issue_year, term_months, s.fully_matured, s.bad_loans""").fetchall()
    for matured, bad, plotted, left_out in rows:
        assert plotted + left_out == bad
        assert left_out == 0 or not matured


def test_scorecard_sample_sizes(con):
    """Bad count of the final test is left out on purpose: it is not looked at before Phase 3."""
    sizes = dict(con.execute("SELECT sample, count(*) FROM scorecard_sample GROUP BY sample").fetchall())
    assert sizes == {"development": 157_993, "validation": 162_570, "final_test": 194_357}
    bad = dict(con.execute("SELECT sample, sum(is_bad) FROM scorecard_sample "
                           "WHERE sample <> 'final_test' GROUP BY sample").fetchall())
    assert bad == {"development": 19_780, "validation": 22_315}


def test_scorecard_samples_have_complete_results(con):
    """No matured in-scope loan may still be unresolved in development or validation."""
    assert one(con, """
        SELECT count(*) FROM loans
        WHERE term_months = 36 AND issue_year BETWEEN 2011 AND 2014
          AND outcome NOT IN ('GOOD', 'BAD')""") == (0,)


def test_lendingclub_grades_rank_risk(con):
    """Bad rate rises from A to F. Grade G has only 49 loans here, too few to rank."""
    rows = con.execute(
        "SELECT segment, bad_rate FROM rpt_default_rate_by_segment "
        "WHERE dimension = 'lendingclub_grade' AND loans >= 500 ORDER BY segment").fetchall()
    assert [grade for grade, _ in rows] == list("ABCDEF")
    rates = [rate for _, rate in rows]
    assert rates == sorted(rates)
