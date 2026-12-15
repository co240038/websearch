"""End-to-end: PDF bytes -> key points + summary."""

from __future__ import annotations

from dataclasses import dataclass, field

from .cleanup import clean_pages
from .keypoints import AnalysisResult, analyze_text
from .pdf import PdfExtractionError, extract_pdf_text
from .tables import TableData

# Add a short "Table on page X: columns ..." bullet per detected table.
TABLE_HEADER_BULLETS = True


@dataclass
class PdfAnalysis(AnalysisResult):
    filename: str = ""
    page_count: int = 0
    pages_with_text: int = 0
    pages_without_text: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    tables: list[TableData] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None


def analyze_pdf(
    data: bytes,
    filename: str = "document.pdf",
    max_points: int = 7,
) -> PdfAnalysis:
    """Analyze an uploaded PDF. Always returns a PdfAnalysis; check `.ok`.

    On failure, `error` carries a human-readable reason (bad file, encrypted,
    or no extractable text) and `formatted` is empty.
    """
    analysis = PdfAnalysis(filename=filename)
    try:
        extraction = extract_pdf_text(data)
    except PdfExtractionError as e:
        analysis.error = str(e)
        return analysis

    analysis.page_count = extraction.page_count
    analysis.pages_with_text = len(extraction.pages_with_text)
    analysis.pages_without_text = len(extraction.pages_without_text)
    analysis.warnings = list(extraction.warnings)
    if extraction.ocr_pages:
        analysis.warnings.append(
            f"OCR used on page(s) {', '.join(map(str, extraction.ocr_pages))} "
            "— lower confidence."
        )

    cleaned = clean_pages(extraction.page_texts)
    analysis.warnings.extend(cleaned.warnings)

    result = analyze_text(cleaned.text, max_points=max_points)
    analysis.key_points = result.key_points
    analysis.summary = result.summary
    analysis.formatted = result.formatted
    analysis.references_dropped = result.references_dropped
    if result.references_dropped:
        analysis.warnings.append(
            "References/bibliography section detected — excluded from "
            "key points and summary."
        )

    analysis.tables = list(extraction.tables)
    if analysis.tables:
        by_page: dict[int, int] = {}
        for t in analysis.tables:
            by_page[t.page] = by_page.get(t.page, 0) + 1
        pages_str = ", ".join(str(p) for p in sorted(by_page))
        analysis.warnings.append(
            f"{len(analysis.tables)} table(s) detected on page(s) "
            f"{pages_str} and excluded from bullets."
        )
        if TABLE_HEADER_BULLETS:
            analysis.key_points = _table_bullets(analysis.tables) + analysis.key_points
            analysis.render()
    return analysis


def _table_bullets(tables: list[TableData]) -> list[str]:
    """One short bullet per table describing its structure, not contents."""
    bullets = []
    for t in sorted(tables, key=lambda t: t.page):
        header = t.header()
        if header:
            cols = ", ".join(c for c in header if c)
            n = max(0, t.n_rows - 1)
            noun = "row" if n == 1 else "rows"
            bullets.append(
                f"Table on page {t.page}: columns {cols} ({n} {noun})."
            )
        else:
            bullets.append(
                f"Table on page {t.page}: {t.n_rows} rows, "
                f"{t.n_cols} columns."
            )
    return bullets
