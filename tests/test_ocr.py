"""OCR fallback tests. Tesseract binary may not be installed — tests that
need it skip with a clear reason; degradation paths always run."""

import io

import pytest

fitz = pytest.importorskip("pymupdf", reason="pymupdf not installed")

from fpdf import FPDF
from PIL import Image, ImageDraw

from websearch.document.pdf import extract_pdf_text
from websearch.document.pipeline import analyze_pdf


def _tesseract_available() -> bool:
    try:
        from websearch.document.pdf import _ensure_tesseract

        return _ensure_tesseract()
    except Exception:
        return False


TESSERACT_AVAILABLE = _tesseract_available()


def _make_image_only_pdf(text: str = "Hello OCR world") -> bytes:
    """PDF whose only content is a raster image of text (no text layer)."""
    img = Image.new("RGB", (900, 300), "white")
    draw = ImageDraw.Draw(img)
    try:
        from PIL import ImageFont

        font = ImageFont.truetype("arial.ttf", 48)
    except Exception:
        font = ImageFont.load_default(size=40)
    draw.text((40, 100), text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    pdf = FPDF()
    pdf.add_page()
    pdf.image(io.BytesIO(img_bytes), x=20, y=50, w=170)
    out = io.BytesIO()
    pdf.output(out)
    return out.getvalue()


def test_scanned_pdf_reports_no_text():
    """An image-only PDF: OCR recovers it when Tesseract exists, otherwise
    a clear error — never a crash either way."""
    result = analyze_pdf(_make_image_only_pdf(), "scan.pdf")
    if TESSERACT_AVAILABLE:
        assert result.ok
        assert result.pages_with_text == 1
        assert any("ocr" in w.lower() for w in result.warnings)
        assert "hello ocr world" in result.formatted.lower()
    else:
        assert not result.ok
        assert result.error
        assert "scanned" in result.error.lower() or "text" in result.error.lower()


def test_mixed_pdf_warns_about_textless_page():
    """One text page + one image page: text page analyzed, warning shown."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.multi_cell(0, 8, "This page has a real text layer about renewable energy.")

    img = Image.new("RGB", (600, 200), "white")
    ImageDraw.Draw(img).text((40, 80), "Image only content", fill="black")
    ib = io.BytesIO()
    img.save(ib, format="PNG")

    pdf.add_page()
    pdf.image(io.BytesIO(ib.getvalue()), x=20, y=50, w=170)
    out = io.BytesIO()
    pdf.output(out)

    ext = extract_pdf_text(out.getvalue())
    assert ext.page_count == 2
    # page 2 has no text layer; with Tesseract it is OCR'd into
    # pages_with_text, otherwise it stays in pages_without_text
    if TESSERACT_AVAILABLE:
        assert ext.pages_with_text == [1, 2]
        assert ext.ocr_pages == [2]
    else:
        assert ext.pages_with_text == [1]
        assert ext.pages_without_text == [2]
    assert ext.warnings  # something was reported about page 2


def test_ocr_recovers_text_when_tesseract_available():
    if not TESSERACT_AVAILABLE:
        pytest.skip("Tesseract binary not installed")
    ext = extract_pdf_text(_make_image_only_pdf("Solar energy is renewable"))
    assert 1 in ext.ocr_pages
    assert "solar" in ext.text.lower() or "energy" in ext.text.lower()


def test_ocr_degradation_message():
    """Without Tesseract, image-only PDF error must say what to install."""
    if TESSERACT_AVAILABLE:
        pytest.skip("Tesseract installed; degradation path not exercised")
    result = analyze_pdf(_make_image_only_pdf(), "scan.pdf")
    assert not result.ok
    assert "tesseract" in result.error.lower() or "ocr" in result.error.lower()
