import io

import pytest
from fpdf import FPDF

from websearch.document.pipeline import analyze_pdf


def make_pdf(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.multi_cell(0, 8, text)
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


DOC = " ".join(
    [
        "Renewable energy adoption is accelerating worldwide.",
        "Solar and wind power now represent the cheapest sources of electricity.",
        "Global investment in renewables reached 500 billion dollars in 2023.",
        "Battery storage costs fell by 90 percent over the past decade.",
        "Government subsidies remain the largest driver of clean energy growth.",
        "Experts predict renewables will supply half of global electricity by 2030.",
        "Fossil fuels still account for the majority of energy consumption today.",
        "The transition requires upgrades to aging electrical grid infrastructure.",
    ]
)


def test_analyze_pdf_end_to_end():
    result = analyze_pdf(make_pdf(DOC), filename="energy.pdf")
    assert result.ok
    assert result.page_count == 1
    assert result.pages_with_text == 1
    assert len(result.key_points) >= 3
    assert "**Key Points**" in result.formatted
    assert "**Summary**" in result.formatted


def test_analyze_pdf_invalid_file():
    result = analyze_pdf(b"not a pdf", filename="bad.pdf")
    assert not result.ok
    assert result.error
    assert result.formatted == ""


def test_analyze_pdf_no_extractable_text():
    """A PDF page with no text ops should report clearly, not crash."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    # only whitespace — extract_text may return "" or whitespace
    pdf.cell(0, 8, "   ")
    buf = io.BytesIO()
    pdf.output(buf)

    result = analyze_pdf(buf.getvalue(), filename="blank.pdf")
    assert not result.ok
    assert "no extractable text" in result.error.lower() or "text" in result.error.lower()
