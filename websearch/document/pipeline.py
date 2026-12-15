"""End-to-end: PDF bytes -> key points + summary."""

from __future__ import annotations

from dataclasses import dataclass, field

from .cleanup import clean_pages
from .keypoints import AnalysisResult, analyze_text
from .pdf import PdfExtractionError, extract_pdf_text


@dataclass
class PdfAnalysis(AnalysisResult):
    filename: str = ""
    page_count: int = 0
    pages_with_text: int = 0
    pages_without_text: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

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
    return analysis
