"""Tests for table detection/exclusion (Problem B)."""

import io

import pytest

from websearch.document import pdf as pdf_module
from websearch.document.pipeline import analyze_pdf
from websearch.document.tables import TableData, detect_table_lines

try:
    from fpdf import FPDF

    HAVE_FPDF = True
except ImportError:
    HAVE_FPDF = False

needs_fpdf = pytest.mark.skipif(not HAVE_FPDF, reason="fpdf2 not installed")


def _pdf_with_table() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(
        0,
        6,
        "Revenue grew steadily through the year, driven by strong "
        "holiday demand across all regions.",
    )
    pdf.ln(4)
    with pdf.table() as t:
        r = t.row()
        for h in ["Quarter", "Revenue", "Profit", "Growth"]:
            r.cell(h)
        for q, rev, pr, g in [
            ("Q1", "$1.2M", "$300K", "4%"),
            ("Q2", "$1.5M", "$420K", "12%"),
            ("Q3", "$1.4M", "$380K", "8%"),
            ("Q4", "$2.1M", "$610K", "21%"),
        ]:
            r = t.row()
            for c in [q, rev, pr, g]:
                r.cell(c)
    pdf.ln(8)
    pdf.multi_cell(
        0,
        6,
        "Profit margins improved as operating costs declined through "
        "the second half of the fiscal year.",
    )
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


# ------------------------------------------------------- unit: heuristic


def test_detect_table_lines_finds_numeric_run():
    lines = [
        "Quarterly financial results for the fiscal year",
        "",
        "Quarter   Revenue   Profit   Growth",
        "Q1   $1.2M   $300K   4%",
        "Q2   $1.5M   $420K   12%",
        "Q3   $1.4M   $380K   8%",
        "Q4   $2.1M   $610K   21%",
        "",
        "Revenue grew steadily through the year.",
    ]
    kept, tables = detect_table_lines(lines, page=1)
    assert len(tables) == 1
    t = tables[0]
    assert t.page == 1
    assert t.n_rows == 5  # header + 4 data rows
    assert t.n_cols == 4
    assert t.header() == ["Quarter", "Revenue", "Profit", "Growth"]
    # table lines removed from prose
    assert not any("$1.2M" in l for l in kept)
    assert any("Revenue grew steadily" in l for l in kept)


def test_detect_table_lines_ignores_prose():
    lines = [
        "In 2020 the company reported 3.5 million users.",
        "Growth continued through 2021 with 12% expansion.",
        "By 2022 revenue reached $4.2M across regions.",
    ]
    kept, tables = detect_table_lines(lines, page=1)
    assert tables == []
    assert len(kept) == 3


def test_detect_table_lines_short_run_not_table():
    lines = [
        "Q1 $1.2M $300K 4%",
        "Q2 $1.5M $420K 12%",
        "Regular prose line with no numbers at all here.",
    ]
    kept, tables = detect_table_lines(lines, page=1)
    assert tables == []


def test_table_data_header_detection():
    t = TableData(
        page=1,
        rows=[
            ["Name", "Age", "City"],
            ["Ann", "30", "Paris"],
            ["Bob", "25", "Rome"],
        ],
    )
    assert t.header() == ["Name", "Age", "City"]
    t2 = TableData(page=1, rows=[["1", "2", "3"], ["4", "5", "6"]])
    assert t2.header() is None


# ------------------------------------------------- integration: fitz path


@needs_fpdf
def test_pymupdf_path_excludes_table_from_output():
    data = _pdf_with_table()
    result = analyze_pdf(data, "report.pdf")
    assert result.ok, result.error

    # table detected with structure
    assert len(result.tables) == 1
    t = result.tables[0]
    assert t.n_rows == 5
    assert t.n_cols == 4
    assert t.header() == ["Quarter", "Revenue", "Profit", "Growth"]

    # table cells nowhere in bullets or summary
    blob = result.formatted
    for bad in ("$1.2M", "$300K", "Q1", "Q4", "21%"):
        assert bad not in blob, f"{bad} leaked into output"

    # prose before AND after the table still produces bullets
    assert any("Revenue grew steadily" in b for b in result.key_points)
    assert any("Profit margins improved" in b for b in result.key_points)

    # warning + header bullet
    assert any("table" in w.lower() for w in result.warnings)
    assert any(
        "Table on page 1" in b and "Quarter" in b for b in result.key_points
    )


@needs_fpdf
def test_pypdf_fallback_excludes_table_from_output(monkeypatch):
    """Force the pypdf path: the line heuristic must still keep table
    cells out of bullets and summary."""
    monkeypatch.setattr(pdf_module, "fitz", None)
    data = _pdf_with_table()
    result = analyze_pdf(data, "report.pdf")
    assert result.ok, result.error

    blob = result.formatted
    for bad in ("$1.2M", "$300K", "Q1", "Q4"):
        assert bad not in blob, f"{bad} leaked via pypdf path"

    # heuristic may or may not recover full structure depending on how
    # pypdf spaces the cells — but IF it finds the table it must be sane
    for t in result.tables:
        assert t.n_rows >= 3
        assert all(isinstance(row, list) for row in t.rows)
