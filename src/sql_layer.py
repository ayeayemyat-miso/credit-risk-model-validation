"""Build the DuckDB database and the SQL reports.

Run from the project root:
    python src/sql_layer.py            # reuse the loaded raw table if nothing changed
    python src/sql_layer.py --reload   # read the CSV again

Reads   data/raw/loan_data.csv and sql/*.sql
Writes  data/processed/credit_risk.duckdb and reports/sql/*.csv
"""
from pathlib import Path
import argparse
import hashlib
import time

import duckdb

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "loan_data.csv"
DB = ROOT / "data" / "processed" / "credit_risk.duckdb"
SQL_DIR = ROOT / "sql"
REPORT_DIR = ROOT / "reports" / "sql"

LOAD_SCRIPT = "01_load_raw.sql"


def run_script(con, name):
    con.execute((SQL_DIR / name).read_text(encoding="utf-8"))


def load_fingerprint(raw_path):
    """Identify the raw file and the load script, so a change to either forces a reload."""
    stat = raw_path.stat()
    script = (SQL_DIR / LOAD_SCRIPT).read_text(encoding="utf-8")
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(script.encode()).hexdigest()


def raw_is_current(con, raw_path):
    """True when raw_loans was loaded from this exact file by this exact script."""
    tables = {row[0] for row in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
    if not {"raw_loans", "load_log"} <= tables:
        return False
    return con.execute("SELECT * FROM load_log").fetchone() == load_fingerprint(raw_path)


def build(con, raw_path, reload=False):
    """Run every SQL script in order; stop if a BLOCKER data check fails."""
    raw_path = Path(raw_path)
    if reload or not raw_is_current(con, raw_path):
        con.execute("SET VARIABLE raw_path = ?", [raw_path.as_posix()])
        run_script(con, LOAD_SCRIPT)
        con.execute("CREATE OR REPLACE TABLE load_log AS SELECT ?::BIGINT AS file_size, "
                    "?::BIGINT AS modified_ns, ?::VARCHAR AS script_hash",
                    list(load_fingerprint(raw_path)))
    for script in sorted(SQL_DIR.glob("*.sql")):
        if script.name != LOAD_SCRIPT:
            run_script(con, script.name)
    failed = con.execute("SELECT check_name, fail_rows FROM rpt_data_quality "
                         "WHERE severity = 'BLOCKER' AND fail_rows <> 0").fetchall()
    if failed:
        raise ValueError(f"Data quality checks failed: {failed}")


def export_reports(con, folder):
    """Save each rpt_ table as CSV (small files, ready for Power BI)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = [row[0] for row in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE starts_with(table_name, 'rpt_') "
        "ORDER BY table_name").fetchall()]
    for name in names:
        con.table(name).write_csv(str(folder / f"{name.removeprefix('rpt_')}.csv"), header=True)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reload", action="store_true", help="read the raw CSV again")
    args = parser.parse_args()
    if not RAW.exists():
        raise SystemExit(f"Raw data not found: {RAW}. See 'Rebuild the scorecard results' in README.md.")
    start = time.time()
    with duckdb.connect(str(DB)) as con:
        build(con, RAW, reload=args.reload)
        names = export_reports(con, REPORT_DIR)
        loans = con.execute("SELECT count(*) FROM loans").fetchone()[0]
        for row in con.execute("SELECT * FROM rpt_data_quality ORDER BY check_no").fetchall():
            print("  %2d %-8s %-45s %10s" % row)
    print(f"{loans:,} loans; {len(names)} reports written to {REPORT_DIR}; "
          f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
