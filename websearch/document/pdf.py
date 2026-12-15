"""PDF text extraction.

Two extraction paths:

1. **PyMuPDF (optional, preferred)** — `page.get_text("blocks")` gives
   positioned blocks, which we sort into reading order with simple
   two-column detection. Also enables OCR fallback for textless pages.
2. **pypdf (always available)** — plain per-page `extract_text()`.

OCR (also optional): pages with no text layer are rendered to an image
and passed through Tesseract via pytesseract. If either piece is missing
the page is simply reported as textless — never a crash.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .tables import TableData, detect_table_lines

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover - depends on optional install
    try:
        import fitz  # older PyMuPDF import name
    except ImportError:
        fitz = None  # type: ignore[assignment]

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None  # type: ignore[assignment]


class PdfExtractionError(Exception):
    """Raised when a PDF cannot be read at all."""


@dataclass
class PdfExtraction:
    text: str                      # all pages joined (raw, pre-cleanup)
    page_texts: list[str]          # per-page raw text, index 0 = page 1
    page_count: int
    pages_with_text: list[int]     # 1-based page numbers
    pages_without_text: list[int]  # 1-based page numbers
    ocr_pages: list[int] = field(default_factory=list)  # 1-based
    extractor: str = "pypdf"
    warnings: list[str] = field(default_factory=list)
    tables: list[TableData] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        return bool(self.pages_with_text)


def _page_has_text(raw: str | None) -> bool:
    return bool(raw and re.search(r"\w", raw))


# ---------------------------------------------------------------- fitz path

_COLUMN_MARGIN_PT = 10.0
_WIDE_BLOCK_RATIO = 0.55

# Font names that indicate math/typeset-symbol spans. CMR is deliberately
# absent: it is also the body font of LaTeX documents, so it can't be used
# as a math signal on its own.
_MATH_FONTS = (
    "CMSY", "CMMI", "CMEX", "CMMI", "MSBM", "Symbol",
    "Cambria Math", "STIX", "Mathematica", "Euclid",
)

# Blocks below this letter ratio are symbol/digit soup, not prose.
_MIN_BLOCK_LETTER_RATIO = 0.5
# Figure-label blocks: at most this many alphabetic words.
_LABEL_MAX_WORDS = 15
# Fraction of words that must look label-like (capitalized/acronym) for a
# short unpunctuated block to count as a caption/heading rather than prose.
_LABEL_WORD_RATIO = 0.8


def _block_letter_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isalpha() for c in chars) / len(chars)


def _is_label_block(text: str) -> bool:
    """Short, unpunctuated, mostly Title Case/ALL CAPS — a caption, figure
    label or heading, not a sentence. Requires >=3 words so single-word
    section headings ("References", "Abstract") survive for downstream
    structure detection."""
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) < 3 or len(words) > _LABEL_MAX_WORDS:
        return False
    if re.search(r"[.!?]", text):
        return False
    label_like = sum(
        1 for w in words if w.isupper() or w[:1].isupper()
    )
    return label_like / len(words) >= _LABEL_WORD_RATIO


def _fitz_blocks(page) -> list[dict]:
    """Return prose blocks for a page as {rect, text, math_frac} dicts.

    Uses get_text("dict") so span font names are available for math-font
    detection. Falls back to plain get_text("blocks") (no font info) if the
    dict call fails.
    """
    blocks: list[dict] = []
    try:
        data = page.get_text("dict")
    except Exception:
        data = None

    if data:
        for b in data.get("blocks", []):
            if b.get("type") != 0:  # text blocks only (1 = image)
                continue
            lines: list[str] = []
            total_chars = 0
            math_chars = 0
            for line in b.get("lines", []):
                spans = line.get("spans", [])
                line_text = "".join(s.get("text", "") for s in spans)
                if line_text.strip():
                    lines.append(line_text)
                for s in spans:
                    t = s.get("text", "")
                    total_chars += len(t)
                    font = (s.get("font") or "").lower()
                    if any(m.lower() in font for m in _MATH_FONTS):
                        math_chars += len(t)
            if not lines:
                continue
            blocks.append(
                {
                    "rect": fitz.Rect(b["bbox"]),
                    "text": "\n".join(lines),
                    "math_frac": math_chars / total_chars if total_chars else 0.0,
                }
            )
        return blocks

    # fallback: plain blocks, no font info
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        if text.strip():
            blocks.append(
                {
                    "rect": fitz.Rect(x0, y0, x1, y1),
                    "text": text,
                    "math_frac": 0.0,
                }
            )
    return blocks


_PAGE_NUM_CHARS_RE = re.compile(r"[\divxlcdm\-–—./\s]+", re.I)


def _looks_like_page_number(text: str) -> bool:
    """Short digit/roman-numeral line — kept so cleanup can count/remove it
    as a page number rather than being dropped as non-prose here."""
    s = text.strip()
    return (
        bool(s)
        and len(s) <= 12
        and bool(re.search(r"\d", s))
        and bool(_PAGE_NUM_CHARS_RE.fullmatch(s))
    )


def _is_prose_block(block: dict) -> bool:
    """Filter non-prose blocks: math fonts, symbol soup, U+FFFD, labels."""
    text = block["text"]
    if "\ufffd" in text:
        return False
    if _looks_like_page_number(text):
        return True
    if _block_letter_ratio(text) < _MIN_BLOCK_LETTER_RATIO:
        return False
    if block.get("math_frac", 0.0) >= 0.5:
        return False
    if _is_label_block(text):
        return False
    return True


def _block_in_tables(rect, table_rects: list) -> bool:
    """True if a text block is mostly covered by a table bounding box."""
    if not table_rects:
        return False
    area = rect.get_area()
    if area <= 0:
        return False
    for tr in table_rects:
        inter = rect & tr
        if not inter.is_empty and inter.get_area() >= 0.3 * area:
            return True
    return False


def _fitz_page_text(page, table_rects: list | None = None) -> str:
    """Extract page text in reading order, handling two-column layouts.

    Non-prose blocks (math, figure labels, symbol soup) and blocks inside
    detected table regions are dropped first. Remaining wide blocks
    (headers, footers, spanning sections) are emitted first in vertical
    order; the rest are split into left/right columns by x-center when a
    clean gutter exists. Blocks are separated by blank lines so downstream
    sentence splitting treats every block boundary as a hard break.
    """
    blocks = [
        b
        for b in _fitz_blocks(page)
        if _is_prose_block(b)
        and not _block_in_tables(b["rect"], table_rects or [])
    ]
    if not blocks:
        return ""

    page_w = page.rect.width
    wide = [b for b in blocks if (b["rect"].x1 - b["rect"].x0) > page_w * _WIDE_BLOCK_RATIO]
    narrow = [b for b in blocks if (b["rect"].x1 - b["rect"].x0) <= page_w * _WIDE_BLOCK_RATIO]

    def _key(b):
        return (b["rect"].y0, b["rect"].x0)

    parts: list[str] = []
    if wide:
        parts += [b["text"].strip() for b in sorted(wide, key=_key)]

    if len(narrow) >= 4:
        mid = page_w / 2
        left = [b for b in narrow if (b["rect"].x0 + b["rect"].x1) / 2 < mid]
        right = [b for b in narrow if (b["rect"].x0 + b["rect"].x1) / 2 >= mid]
        # clean gutter: nothing from the left column reaches into the right
        if (
            left and right
            and max(b["rect"].x1 for b in left) < min(b["rect"].x0 for b in right) - _COLUMN_MARGIN_PT
        ):
            parts += [b["text"].strip() for b in sorted(left, key=_key)]
            parts += [b["text"].strip() for b in sorted(right, key=_key)]
            return "\n\n".join(p for p in parts if p)

    # single column (or ambiguous): sort blocks top-to-bottom, left-to-right
    parts += [b["text"].strip() for b in sorted(narrow, key=_key)]
    return "\n\n".join(p for p in parts if p)


def _fitz_page_tables(page, page_no: int) -> tuple[list[TableData], list | None]:
    """Detect tables via page.find_tables().

    Returns (tables, rects). rects is None when find_tables is unavailable
    or fails — callers then fall back to the line heuristic.
    """
    if not hasattr(page, "find_tables"):
        return [], None
    try:
        finder = page.find_tables()
    except Exception:
        return [], None
    tables: list[TableData] = []
    rects = []
    for t in finder.tables:
        try:
            raw_rows = t.extract()
        except Exception:
            continue
        rows = [
            [(c or "").strip() for c in r]
            for r in raw_rows
        ]
        rows = [r for r in rows if any(c for c in r)]
        if rows:
            tables.append(TableData(page=page_no, rows=rows, source="pymupdf"))
            rects.append(fitz.Rect(t.bbox))
    return tables, rects


_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
]
_tesseract_ok: bool | None = None


def _ensure_tesseract() -> bool:
    """Locate the Tesseract binary: PATH first, then common install dirs."""
    global _tesseract_ok
    if _tesseract_ok is not None:
        return _tesseract_ok
    if pytesseract is None:
        _tesseract_ok = False
        return False
    try:
        pytesseract.get_tesseract_version()
        _tesseract_ok = True
        return True
    except Exception:
        pass
    for cand in _TESSERACT_CANDIDATES:
        if os.path.exists(cand):
            pytesseract.pytesseract.tesseract_cmd = cand
            try:
                pytesseract.get_tesseract_version()
                _tesseract_ok = True
                return True
            except Exception:
                continue
    _tesseract_ok = False
    return False


def _ocr_page(fitz_page) -> tuple[str | None, str | None]:
    """Render a page and OCR it. Returns (text, error_message)."""
    if fitz is None or pytesseract is None:
        return None, "ocr-unavailable"
    if not _ensure_tesseract():
        return None, "tesseract-missing"
    try:
        from PIL import Image

        pix = fitz_page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img).strip(), None
    except Exception as e:
        name = type(e).__name__
        if "TesseractNotFound" in name or "tesseract" in str(e).lower():
            return None, "tesseract-missing"
        return None, f"{name}: {e}"


def _extract_with_fitz(data: bytes) -> PdfExtraction | None:
    """Try the PyMuPDF path. Returns None if fitz can't handle the file."""
    if fitz is None:
        return None
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return None

    if doc.needs_pass:
        if doc.authenticate("") == 0:
            doc.close()
            raise PdfExtractionError(
                "This PDF is password-protected and cannot be opened."
            )

    page_texts: list[str] = []
    ocr_pages: list[int] = []
    warnings: list[str] = []
    ocr_warned: set[str] = set()  # dedupe repeated OCR warnings
    ocr_attempted = False
    all_tables: list[TableData] = []

    for i, page in enumerate(doc, start=1):
        page_tables, table_rects = _fitz_page_tables(page, i)
        all_tables.extend(page_tables)
        text = _fitz_page_text(page, table_rects)
        if not page_tables:
            # find_tables unavailable or found nothing: fall back to the
            # line heuristic on the assembled page text
            kept_lines, heur_tables = detect_table_lines(text.split("\n"), i)
            all_tables.extend(heur_tables)
            text = "\n".join(kept_lines)
        if not _page_has_text(text):
            ocr_attempted = True
            ocr_text, ocr_err = _ocr_page(page)
            if ocr_text:
                text = ocr_text
                ocr_pages.append(i)
            elif ocr_err == "tesseract-missing":
                if "tesseract-missing" not in ocr_warned:
                    ocr_warned.add("tesseract-missing")
                    warnings.append(
                        "Tesseract OCR is not installed — pages without a "
                        "text layer cannot be read. Install Tesseract "
                        "(UB-Mannheim installer on Windows) to enable OCR."
                    )
            elif ocr_err == "ocr-unavailable":
                if "ocr-unavailable" not in ocr_warned:
                    ocr_warned.add("ocr-unavailable")
                    warnings.append(
                        "OCR unavailable: install pytesseract to recover "
                        "text from scanned pages."
                    )
            elif ocr_err:
                if ocr_err not in ocr_warned:
                    ocr_warned.add(ocr_err)
                    warnings.append(f"Page {i}: OCR failed ({ocr_err})")
        page_texts.append(text)

    doc.close()

    with_text = [i for i, t in enumerate(page_texts, 1) if _page_has_text(t)]
    without = [i for i in range(1, len(page_texts) + 1) if i not in with_text]

    if not with_text:
        detail = ""
        if "tesseract-missing" in ocr_warned:
            detail = (
                " Tesseract OCR is not installed — install it "
                "(UB-Mannheim installer on Windows) to read scanned pages."
            )
        elif "ocr-unavailable" in ocr_warned:
            detail = " Install pytesseract to enable OCR for scanned pages."
        raise PdfExtractionError(
            "No extractable text found. This PDF appears to contain only "
            "images or scanned pages — OCR would be required." + detail
        )

    if ocr_pages:
        warnings.append(
            f"Pages {', '.join(map(str, ocr_pages))} had no text layer and "
            "were recovered via OCR — treat that text as lower confidence."
        )
    if without:
        warnings.append(
            f"{len(without)} of {len(page_texts)} page(s) had no extractable "
            f"text (pages {', '.join(map(str, without[:10]))}"
            f"{'…' if len(without) > 10 else ''})."
        )

    return PdfExtraction(
        text="\n".join(page_texts),
        page_texts=page_texts,
        page_count=len(page_texts),
        pages_with_text=with_text,
        pages_without_text=without,
        ocr_pages=ocr_pages,
        extractor="pymupdf",
        warnings=warnings,
        tables=all_tables,
    )


# ---------------------------------------------------------------- pypdf path

def _extract_with_pypdf(data: bytes) -> PdfExtraction:
    try:
        reader = PdfReader(io.BytesIO(data))
    except PdfReadError as e:
        raise PdfExtractionError(f"Could not read PDF: {e}") from e
    except Exception as e:
        raise PdfExtractionError(f"Unexpected error reading PDF: {e}") from e

    if reader.is_encrypted:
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

    page_texts: list[str] = []
    warnings: list[str] = []
    all_tables: list[TableData] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as e:
            warnings.append(f"Page {i}: text extraction failed ({e})")
            raw = ""
        kept_lines, page_tables = detect_table_lines(raw.split("\n"), i)
        all_tables.extend(page_tables)
        page_texts.append("\n".join(kept_lines))

    with_text = [i for i, t in enumerate(page_texts, 1) if _page_has_text(t)]
    without = [i for i in range(1, page_count + 1) if i not in with_text]

    if not with_text:
        raise PdfExtractionError(
            "No extractable text found. This PDF is likely a scanned "
            "document or contains only images — OCR would be required. "
            "Install pymupdf + pytesseract and the Tesseract binary to "
            "enable OCR for scanned pages."
        )

    if without:
        warnings.append(
            f"{len(without)} of {page_count} page(s) had no extractable "
            f"text (pages {', '.join(map(str, without[:10]))}"
            f"{'…' if len(without) > 10 else ''}) — likely images or "
            "scanned pages."
        )
        if fitz is None:
            warnings.append(
                "OCR unavailable: install pymupdf to enable text "
                "recovery for scanned pages."
            )

    return PdfExtraction(
        text="\n".join(page_texts),
        page_texts=page_texts,
        page_count=page_count,
        pages_with_text=with_text,
        pages_without_text=without,
        extractor="pypdf",
        warnings=warnings,
        tables=all_tables,
    )


def extract_pdf_text(data: bytes) -> PdfExtraction:
    """Extract text from PDF bytes. Prefers PyMuPDF, falls back to pypdf."""
    if fitz is not None:
        try:
            result = _extract_with_fitz(data)
            if result is not None:
                return result
        except PdfExtractionError:
            raise
        except Exception:
            pass  # fall through to pypdf
    return _extract_with_pypdf(data)
