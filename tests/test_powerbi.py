"""The Power BI files read the published reports. These checks read the files as text:
they do not open Power BI."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
POWERBI = ROOT / "powerbi"
TABLES = POWERBI / "CreditRiskMonitoring.SemanticModel" / "definition" / "tables"
PAGES = POWERBI / "CreditRiskMonitoring.Report" / "definition" / "pages"
SOURCES = {
    "Portfolio by grade": ["sql/portfolio_by_grade.csv"],
    "Portfolio by status": ["sql/portfolio_by_status.csv"],
    "Segments": ["sql/default_rate_by_segment.csv"],
    "Vintage curve": ["sql/vintage_curve.csv"],
    "Vintage summary": ["sql/vintage_summary.csv"],
    "Scorecard by quarter": ["validation/validation/by_quarter.csv", "validation/final_test/by_quarter.csv"],
    "Scorecard limits": ["validation/validation/limits.csv", "validation/final_test/limits.csv"],
}
YEARS = [("validation", "2014"), ("final_test", "2015 final test")]


def text_of(table):
    return (TABLES / f"{table}.tmdl").read_text(encoding="utf-8")


def quoted(text):
    return re.findall(r'"([^"]+)"', text)


def files_read(table):
    text = text_of(table)
    files = re.findall(r'File\.Contents\(DataFolder & "([^"]+)"\)', text)
    for name in re.findall(r'"validation\\" & folder & "\\([^"]+)"', text):
        files += [f"validation/{folder}/{name}" for folder, _ in re.findall(r'Read\("(\w+)", "([^"]+)"\)', text)]
    return [f.replace("\\", "/") for f in files]


def columns_after_query(table):
    """Column names once the query has selected, added and renamed columns."""
    text = text_of(table)
    names = quoted(re.search(r"SelectColumns\([^,]+, \{(.*?)\}\)", text).group(1))
    names += [n for n in re.findall(r'AddColumn\(Typed, "([^"]+)"', text)]
    renamed = re.search(r"RenameColumns\(\w+, \{(.*)\}\)", text)
    pairs = dict(re.findall(r'\{"([^"]+)", "([^"]+)"\}', renamed.group(1))) if renamed else {}
    return {pairs.get(n, n) for n in names}


def model_fields():
    fields = set()
    for path in TABLES.glob("*.tmdl"):
        for kind, name in re.findall(r"^\t(measure|column) ('[^']+'|\w+)", path.read_text(encoding="utf-8"), re.M):
            fields.add((path.stem, kind.capitalize(), name.strip("'")))
    return fields


def fields_used(node):
    if isinstance(node, dict):
        for kind in ("Measure", "Column"):
            source = node.get(kind, {})
            if isinstance(source, dict) and "Property" in source:
                entity = source["Expression"]["SourceRef"].get("Entity")
                if entity:
                    yield entity, kind, source["Property"]
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from fields_used(item)


@pytest.mark.parametrize("table", SOURCES)
def test_each_table_reads_the_expected_files_and_columns(table):
    assert files_read(table) == SOURCES[table]
    text = text_of(table)
    selected = set(quoted(re.search(r"SelectColumns\([^,]+, \{(.*?)\}\)", text).group(1))) - {"Sample"}
    typed = set(re.findall(r'\{"([^"]+)"', re.search(r"TransformColumnTypes\(Kept, \{(.*?)\}, \"en-US\"", text).group(1)))
    assert selected and selected == typed
    for source in SOURCES[table]:
        assert selected <= set(pd.read_csv(ROOT / "reports" / source).columns)


@pytest.mark.parametrize("table", SOURCES)
def test_model_columns_come_out_of_the_query(table):
    sources = set(re.findall(r"sourceColumn: (.+)", text_of(table)))
    assert sources and sources <= columns_after_query(table)


@pytest.mark.parametrize("table", ["Scorecard by quarter", "Scorecard limits"])
def test_each_year_is_read_from_its_own_folder(table):
    assert re.findall(r'Read\("(\w+)", "([^"]+)"\)', text_of(table)) == YEARS


def test_every_field_on_a_page_exists_in_the_model():
    visuals = list(PAGES.glob("*/visuals/*/visual.json"))
    used = {f for path in visuals for f in fields_used(json.loads(path.read_text(encoding="utf-8")))}
    assert len(used) > 20
    assert used <= model_fields()


def test_page_interactions_name_real_visuals():
    page = json.loads((PAGES / "portfolio" / "page.json").read_text(encoding="utf-8"))
    names = {path.parent.name for path in (PAGES / "portfolio").glob("visuals/*/visual.json")}
    pairs = {(i["source"], i["target"]) for i in page["visualInteractions"]}
    # The grade and status tables are not linked, so a click must not filter only half of the page.
    data_visuals = {n for n in names if "textbox" not in n}
    assert pairs == {(a, b) for a in data_visuals for b in data_visuals if a != b}
    assert {i["type"] for i in page["visualInteractions"]} == {"NoFilter"}


@pytest.mark.parametrize("table, measure, published", [
    ("Vintage summary", "Bad rate to date", "bad_rate_to_date"),
    ("Vintage curve", "Cumulative bad rate", "cumulative_bad_rate"),
    ("Segments", "Segment bad rate", "bad_rate"),
])
def test_bad_rate_formulas_give_the_published_rates(table, measure, published):
    formula = re.search(rf"measure '{measure}' = (.+)", text_of(table)).group(1)
    top, bottom = re.search(rf"DIVIDE\(SUM\('{table}'\[(\w+)\]\), SUM\('{table}'\[(\w+)\]\)\)", formula).groups()
    data = pd.read_csv(ROOT / "reports" / SOURCES[table][0])
    pd.testing.assert_series_equal(data[top] / data[bottom], data[published], check_names=False, atol=1e-9)
    if table.startswith("Vintage"):
        assert formula.startswith("IF(HASONEVALUE('Term'[Term (months)])")
