import io

import pytest
from fpdf import FPDF

from websearch.document.pdf import (
    PdfExtractionError,
    extract_pdf_text,
)


def make_pdf(pages_text: list[str]) -> bytes:
    pdf = FPDF()
    for text in pages_text:
        pdf.add_page()
        pdf.set_font("helvetica", size=12)
        for line in text.split("\n"):
            pdf.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


SAMPLE = """Machine learning is a branch of artificial intelligence.
It enables computers to learn patterns from data without explicit programming.
Supervised learning uses labeled examples to train models.
Unsupervised learning finds structure in unlabeled data.
Deep learning uses neural networks with many layers.
These techniques power modern applications like image recognition."""


def test_extract_text_from_pdf():
    data = make_pdf([SAMPLE])
    result = extract_pdf_text(data)
    assert result.page_count == 1
    assert result.pages_with_text == [1]
    assert "machine learning" in result.text.lower()


def test_extract_multi_page():
    data = make_pdf(["First page content about cats.", "Second page about dogs."])
    result = extract_pdf_text(data)
    assert result.page_count == 2
    assert result.pages_with_text == [1, 2]
    assert "cats" in result.text and "dogs" in result.text


def test_invalid_pdf_raises():
    with pytest.raises(PdfExtractionError, match="Could not read PDF"):
        extract_pdf_text(b"this is not a pdf at all")


def test_empty_bytes_raises():
    with pytest.raises(PdfExtractionError):
        extract_pdf_text(b"")


def test_page_without_text_reported():
    # page 2 has no text content (blank page)
    data = make_pdf([SAMPLE, ""])
    result = extract_pdf_text(data)
    assert result.pages_with_text == [1]
    assert result.pages_without_text == [2]
    assert any("no extractable text" in w for w in result.warnings)
