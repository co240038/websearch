"""Table detection for PDF extraction.

Two paths:

1. **PyMuPDF `page.find_tables()`** (preferred): returns real row/column
   structure plus bounding boxes, which also lets the extractor exclude
   table text from the prose stream.
2. **Line heuristic** (pypdf fallback): runs of >=3 short lines whose
   tokens are mostly numbers/currency/percentages/dates are treated as
   table rows. Cruder — cell boundaries are guessed from whitespace.

Tables never feed bullets or the summary; they are returned separately.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# A token that looks like a number, currency amount, percentage or date.
_NUMERIC_TOKEN_RE = re.compile(
    r"^[($€£¥±]?\+?-?[\d][\d,.\-\/]*[A-Za-z%]?$"
)
# Lines longer than this are prose, not table rows.
_MAX_TABLE_LINE_CHARS = 200
# A table needs at least this many consecutive candidate rows.
MIN_TABLE_ROWS = 3

# Split a row into cells on runs of 2+ spaces or tabs; fall back to
# single-space tokens when the extractor didn't preserve column gaps.
_CELL_SPLIT_RE = re.compile(r"[ \t]{2,}|\t+")


@dataclass
class TableData:
    page: int                     # 1-based page number
    rows: list[list[str]] = field(default_factory=list)
    source: str = "heuristic"     # "pymupdf" | "heuristic"

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def header(self) -> list[str] | None:
        """First row if it looks like a header (mostly non-numeric cells)."""
        if not self.rows:
            return None
        first = self.rows[0]
        numeric = sum(
            1 for c in first if _NUMERIC_TOKEN_RE.match(c.strip(".,;:()"))
        )
        if first and numeric <= len(first) / 2:
            return first
        return None


def _numeric_token_count(line: str) -> int:
    return sum(
        1
        for tok in line.split()
        if _NUMERIC_TOKEN_RE.match(tok.strip(".,;:()[]"))
    )


def _is_row_candidate(line: str) -> bool:
    s = line.strip()
    return (
        bool(s)
        and len(s) <= _MAX_TABLE_LINE_CHARS
        and _numeric_token_count(s) >= 3
    )


def _split_cells(line: str) -> list[str]:
    cells = [c.strip() for c in _CELL_SPLIT_RE.split(line.strip()) if c.strip()]
    if len(cells) >= 2:
        return cells
    return line.split()


def _looks_like_header(line: str) -> bool:
    """Short, mostly-alphabetic line — plausible table header row."""
    s = line.strip()
    if not s or len(s) > _MAX_TABLE_LINE_CHARS:
        return False
    words = re.findall(r"[A-Za-z]+", s)
    return len(words) >= 2 and _numeric_token_count(s) == 0


def detect_table_lines(lines: list[str], page: int) -> tuple[list[str], list[TableData]]:
    """Split `lines` into (prose_lines, tables).

    A table is >=MIN_TABLE_ROWS consecutive short lines that each contain
    >=3 numeric-ish tokens; one preceding short alpha line is absorbed as
    the header row when present.
    """
    kept: list[str] = []
    tables: list[TableData] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not _is_row_candidate(line):
            kept.append(line)
            i += 1
            continue
        # start of a candidate run
        j = i
        while j < n and _is_row_candidate(lines[j]):
            j += 1
        run = list(range(i, j))
        if len(run) >= MIN_TABLE_ROWS:
            # absorb one preceding short alpha line as header
            header_cells: list[str] | None = None
            if kept and kept[-1].strip() and _looks_like_header(kept[-1]):
                header_line = kept.pop()
                header_cells = _split_cells(header_line)
            rows = []
            if header_cells:
                rows.append(header_cells)
            rows += [_split_cells(lines[k]) for k in run]
            tables.append(TableData(page=page, rows=rows, source="heuristic"))
        else:
            kept.extend(lines[k] for k in run)
        i = j
    return kept, tables
