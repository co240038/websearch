"""Text-cleanup stage between PDF extraction and analysis.

Operates on per-page text (page boundaries matter for header/footer
detection) and returns one cleaned document string.

Stages:
1. Unicode normalization (NFKC): ligatures, smart quotes, nbsp, etc.
2. Hyphenation repair: "informa-\\ntion" -> "information" (only when the
   next line starts lowercase — preserves real hyphenated words).
3. Line joining: wrapped lines become paragraphs.
4. Repeated header/footer removal: normalized lines appearing at the top
   or bottom of >=50% of pages are dropped, plus standalone page numbers.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from ..text.text_utils import (
    has_formula_shape,
    has_math_run,
    letter_ratio,
    strip_replacement_chars,
)

HEADER_FOOTER_RATIO = 0.5
EDGE_LINES = 3  # top/bottom N lines considered "edge" positions

_PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s*)?[\divxlcdm\-–—./\s]+\s*$", re.I)
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n\s*(\w)")
_WS_RE = re.compile(r"\s+")


@dataclass
class CleanupResult:
    text: str
    headers_removed: int = 0
    footers_removed: int = 0
    page_numbers_removed: int = 0
    warnings: list[str] = field(default_factory=list)


_SMART_PUNCT = str.maketrans(
    {
        "‘": "'", "’": "'", "‚": "'", "‛": "'",
        "“": '"', "”": '"', "„": '"', "‟": '"',
        "–": "-", "—": "-", "―": "-",
        "…": "...",
    }
)

# Lines longer than this are body text, never header/footer candidates.
_MAX_EDGE_LINE_CHARS = 100

# Line-level prose gate (mainly for the pypdf path, which has no font info):
# drop lines that are symbol soup, math fragments, or replacement chars.
_MIN_LINE_LETTER_RATIO = 0.5


def _is_noise_line(line: str) -> bool:
    s = strip_replacement_chars(line.strip())
    if not s:
        return False
    if "\ufffd" in line:
        return True
    # Keep short bracketed lines ending in sentence punctuation — they are
    # citation markers whose period is a real sentence boundary.
    if (
        len(s) <= 80
        and ("[" in s or "(" in s)
        and s.endswith((".", "!", "?"))
    ):
        return False
    if letter_ratio(s) < _MIN_LINE_LETTER_RATIO:
        return True
    if has_math_run(s) or has_formula_shape(s):
        return True
    return False


# Leading bullet glyphs and stray math symbols extracted from list markers
# ("• The encoder..." often arrives as "∈ The encoder...").
_LEADING_SYMBOLS_RE = re.compile(
    r"^[\s•·∗●○▪‣⁃∈∉∑∫√∂≈≠≤≥±×÷∩∪⊂⊃∅→←↔⇒⇔∝∞∧∨¬−\-–—]+\s+"
)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_SMART_PUNCT)


def _norm_key(line: str) -> str:
    """Comparison key: lowercase, digits/punct stripped, whitespace collapsed."""
    line = _WS_RE.sub(" ", line.strip().lower())
    line = re.sub(r"[\d\W_]+", "", line)  # keep only letters
    return line


def _is_page_number(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 12:
        return False
    if _PAGE_NUMBER_RE.match(s) and re.search(r"\d", s):
        return True
    return bool(re.fullmatch(r"(?:page\s+)?\d{1,4}", s, re.I))


def _repair_hyphenation(text: str) -> str:
    def repl(m: re.Match) -> str:
        before, after = m.group(1), m.group(2)
        # lowercase continuation => word was split across the line break
        return before + after if after.islower() else before + "-" + after

    return _HYPHEN_BREAK_RE.sub(repl, text)


def _join_wrapped_lines(page_text: str) -> str:
    """Collapse single newlines to spaces; blank lines stay paragraph breaks."""
    out_lines = []
    for line in page_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            out_lines.append("")
        else:
            if out_lines and out_lines[-1]:
                out_lines[-1] += " " + stripped
            else:
                out_lines.append(stripped)
    # collapse 3+ newlines to a paragraph break
    text = "\n".join(out_lines)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def _edge_size(n_lines: int) -> int:
    """How many lines at each edge count as 'edge' for a page with
    `n_lines` non-empty lines. Scales down on short pages so body text
    near the middle is never mistaken for a header/footer."""
    return min(EDGE_LINES, max(1, n_lines // 4))


def _edge_candidates(lines: list[str]) -> tuple[list[str], list[str]]:
    """(top_edge, bottom_edge) raw lines eligible as header/footer."""
    non_empty = [l for l in lines if l.strip()]
    edge = _edge_size(len(non_empty))
    eligible = [
        l for l in non_empty if len(l.strip()) <= _MAX_EDGE_LINE_CHARS
    ]
    return eligible[:edge], eligible[-edge:] if edge else []


def _find_repeated_edge_lines(pages_lines: list[list[str]]) -> set[str]:
    """Normalized line keys appearing at top/bottom of >=50% of pages."""
    n = len(pages_lines)
    if n < 2:
        return set()
    threshold = max(2, (n + 1) // 2)  # ceil(50% of pages)

    top_counts: dict[str, int] = {}
    bottom_counts: dict[str, int] = {}
    for lines in pages_lines:
        top, bottom = _edge_candidates(lines)
        for l in top:
            k = _norm_key(l)
            if k:
                top_counts[k] = top_counts.get(k, 0) + 1
        for l in bottom:
            k = _norm_key(l)
            if k:
                bottom_counts[k] = bottom_counts.get(k, 0) + 1

    repeated = {
        k for k, c in top_counts.items() if c >= threshold
    } | {
        k for k, c in bottom_counts.items() if c >= threshold
    }
    # never treat very short/generic keys (e.g. a lone "the") as headers
    return {k for k in repeated if len(k) >= 8}


def clean_pages(page_texts: list[str]) -> CleanupResult:
    """Clean per-page extracted text into one document string."""
    result = CleanupResult(text="")
    if not page_texts:
        return result

    normalized_pages = [_normalize(t) for t in page_texts]
    hyphen_fixed = [_repair_hyphenation(t) for t in normalized_pages]

    pages_lines = [[l for l in t.split("\n")] for t in hyphen_fixed]
    repeated = _find_repeated_edge_lines(pages_lines)

    cleaned_pages: list[str] = []
    for lines in pages_lines:
        top_edge, bottom_edge = _edge_candidates(lines)
        edge_keys = {_norm_key(l) for l in top_edge + bottom_edge}
        kept: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                # preserve blank lines: they are paragraph/block boundaries
                kept.append("")
                continue
            key = _norm_key(stripped)
            if key and key in edge_keys and key in repeated:
                result.headers_removed += 1
                continue
            if _is_page_number(stripped):
                result.page_numbers_removed += 1
                continue
            if _is_noise_line(stripped):
                continue
            stripped = _LEADING_SYMBOLS_RE.sub("", stripped).strip()
            if not stripped:
                continue
            kept.append(stripped)
        cleaned_pages.append(_join_wrapped_lines("\n".join(kept)))

    result.text = "\n\n".join(p for p in cleaned_pages if p)
    if result.headers_removed:
        result.warnings.append(
            f"Removed {result.headers_removed} repeated header/footer line(s)."
        )
    return result
