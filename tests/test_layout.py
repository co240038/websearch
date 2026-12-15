"""Layout tests: two-column reading order, repeated headers/footers."""

import io

import pytest

fitz = pytest.importorskip("pymupdf", reason="pymupdf not installed")

from fpdf import FPDF

from websearch.document.cleanup import clean_pages
from websearch.document.pdf import extract_pdf_text


def _make_two_column_pdf() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(False)
    # left column
    pdf.set_xy(15, 30)
    pdf.set_font("helvetica", size=11)
    pdf.multi_cell(
        80, 6,
        "Alpha left column starts here with important facts. "
        "The left column contains the first half of the document content. "
        "Readers should finish this entire column before moving right.",
    )
    # right column
    pdf.set_xy(110, 30)
    pdf.multi_cell(
        80, 6,
        "Beta right column starts here with different facts. "
        "The right column holds the second half of the document. "
        "It must be read only after the left column is complete.",
    )
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


def _make_header_footer_pdf(n_pages: int = 3) -> bytes:
    pdf = FPDF()
    for i in range(1, n_pages + 1):
        pdf.add_page()
        pdf.set_font("helvetica", size=10)
        # repeated header at top of every page
        pdf.set_xy(15, 10)
        pdf.cell(0, 6, "CONFIDENTIAL ANNUAL REPORT", new_x="LMARGIN", new_y="NEXT")
        # body
        pdf.set_xy(15, 30)
        pdf.set_font("helvetica", size=11)
        pdf.multi_cell(
            0, 6,
            f"Body content for page {i} discusses unique topic number {i} "
            "with several sentences of real substance about the subject "
            "matter, including detailed analysis and supporting evidence "
            "that makes this paragraph far too long to be a page header.",
        )
        # page number at bottom
        pdf.set_xy(100, 280)
        pdf.cell(0, 6, str(i))
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


def test_two_column_reading_order():
    data = _make_two_column_pdf()
    ext = extract_pdf_text(data)
    cleaned = clean_pages(ext.page_texts).text

    left_pos = cleaned.find("Alpha left column")
    right_pos = cleaned.find("Beta right column")
    assert left_pos >= 0 and right_pos >= 0
    # entire left column must come before the right column
    assert left_pos < right_pos
    # and the left column's last sentence precedes the right column's first
    assert cleaned.find("before moving right") < right_pos


def test_repeated_header_and_page_numbers_removed():
    data = _make_header_footer_pdf(3)
    ext = extract_pdf_text(data)
    assert ext.extractor == "pymupdf"
    cleaned = clean_pages(ext.page_texts)

    assert "CONFIDENTIAL ANNUAL REPORT" not in cleaned.text
    assert cleaned.page_numbers_removed >= 3
    # body content survives
    assert "unique topic number 1" in cleaned.text
    assert "unique topic number 3" in cleaned.text


def test_pypdf_fallback_still_works(monkeypatch):
    """If fitz extraction fails, pypdf path still produces text."""
    import websearch.document.pdf as pdfmod

    data = _make_header_footer_pdf(1)
    monkeypatch.setattr(pdfmod, "fitz", None)
    ext = extract_pdf_text(data)
    assert ext.extractor == "pypdf"
    assert ext.has_text
