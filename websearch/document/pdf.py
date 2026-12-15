"""PDF text extraction via pypdf (pure Python — deploy-friendly)."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PdfExtractionError(Exception):
    """Raised when a PDF cannot be read at all."""


@dataclass
class PdfExtraction:
    text: str                      # all pages joined with form feeds
    page_count: int
    pages_with_text: list[int]     # 1-based page numbers
    pages_without_text: list[int]  # 1-based page numbers
    warnings: list[str] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        return bool(self.pages_with_text)


def _page_has_text(raw: str | None) -> bool:
    return bool(raw and re.search(r"\w", raw))


def extract_pdf_text(data: bytes) -> PdfExtraction:
    """Extract selectable text from PDF bytes.

    Raises PdfExtractionError for non-PDFs, unreadable files, and
    password-protected PDFs we cannot open. Pages that yield no text are
    reported in pages_without_text rather than failing the whole file.
    """
    try:
        reader = PdfReader(io.BytesIO(data))
    except PdfReadError as e:
        raise PdfExtractionError(f"Could not read PDF: {e}") from e
    except Exception as e:
        raise PdfExtractionError(f"Unexpected error reading PDF: {e}") from e

    if reader.is_encrypted:
        # Try the empty password — many "encrypted" PDFs open with it.
        try:
            result = reader.decrypt("")
        except Exception:
            result = 0
        if result == 0:
            raise PdfExtractionError(
                "This PDF is password-protected and cannot be opened."
            )

    page_count = len(reader.pages)
    if page_count == 0:
        raise PdfExtractionError("PDF contains no pages.")

    texts: list[str] = []
    with_text: list[int] = []
    without_text: list[int] = []
    warnings: list[str] = []

    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as e:
            warnings.append(f"Page {i}: text extraction failed ({e})")
            raw = ""
        texts.append(raw)
        if _page_has_text(raw):
            with_text.append(i)
        else:
            without_text.append(i)

    extraction = PdfExtraction(
        text="\n".join(texts),
        page_count=page_count,
        pages_with_text=with_text,
        pages_without_text=without_text,
        warnings=warnings,
    )

    if not extraction.has_text:
        raise PdfExtractionError(
            "No extractable text found. This PDF is likely a scanned "
            "document or contains only images — OCR would be required."
        )

    if without_text:
        extraction.warnings.append(
            f"{len(without_text)} of {page_count} page(s) had no extractable "
            f"text (pages {', '.join(map(str, without_text[:10]))}"
            f"{'…' if len(without_text) > 10 else ''}) — likely images or "
            "scanned pages."
        )

    return extraction
