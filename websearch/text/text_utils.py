"""Shared text helpers: sentence splitting, content words, similarity, dedup.

Single home for logic reused by the summarizer and the key-point extractor
so both stay consistent.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Iterable, TypeVar

from .tokenizer import STOPWORDS, TOKEN_RE

# Two sentences/items whose content-word Jaccard similarity meets or exceeds
# this threshold are treated as duplicates.
DUPLICATE_THRESHOLD = 0.6

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])")

# ---------------------------------------------------------------- prose gates
# Minimum fraction of non-space characters that must be letters for a
# sentence/line to count as prose. Catches extracted math, symbol soup and
# table-cell runs.
MIN_LETTER_RATIO = 0.75

# A run of this many math-operator characters (spaces allowed between them)
# marks a formula fragment, not prose.
_MATH_CHARS = "=+−-*/^<>≈≠≤≥±×÷∑∫√∂∇∈∉∏∐∗∧∨¬→←↔⇒⇔∝∞∩∪⊂⊃∅°′″·"
_MATH_RUN_RE = re.compile(
    r"(?:[" + re.escape(_MATH_CHARS) + r"]\s*){%d,}" % 3
)

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")

# Lines/paragraphs that head a bibliography — everything after is references.
_REFERENCES_HEADING_RE = re.compile(
    r"^\s*(?:\d{1,2}\.?\s*)?"
    r"(?:references|bibliography|works\s+cited|literature\s+cited)"
    r"\s*:?\s*$",
    re.I,
)
# A sentence that is itself a bibliography entry, not prose.
_REFERENCE_ENTRY_RES = [
    re.compile(p, re.I)
    for p in (
        r"\barXiv\s+preprint\b",
        r"\bIn\s+Proceedings\s+of\b",
        r"\bIn\s+proc\.\b",
        r"\bpp?\.\s*\d+\s*[-–]\s*\d+",
        r"\bpages?\s+\d+\s*[-–]\s*\d+",
        r"\bJournal\s+of\b.{0,60}\b\d{4}\b",
        r"\bTransactions\s+on\b.{0,60}\b\d{4}\b",
        r"\bet\s+al\.?,?\s+\d{4}[a-z]?\s*,",   # "et al., 2020,"
        r"^\s*\[\d{1,3}\]",                    # "[12] Author. Title..."
    )
]


def strip_replacement_chars(text: str) -> str:
    """Remove U+FFFD and stray control characters from extracted text."""
    return _CONTROL_RE.sub("", text)


def letter_ratio(text: str) -> float:
    """Fraction of non-space characters that are letters (0.0 if empty)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isalpha() for c in chars) / len(chars)


def has_math_run(text: str) -> bool:
    """True if `text` contains a run of 3+ math-operator characters."""
    return bool(_MATH_RUN_RE.search(strip_replacement_chars(text)))


# Characters that appear in formula typography. A sentence with an equals
# sign AND several of these is an extracted equation fragment, not prose.
_FORMULA_CHARS = "^_()[]{}*/+-–—=∑∫√∂≈≠≤≥±×÷∈∏"
_FORMULA_RE = re.compile(r"[A-Za-z\)\]]\s*=\s*[\(\[A-Za-z]")


def has_formula_shape(text: str) -> bool:
    """True for extracted equation fragments like "MultiHead(Q,K,V) = ..."."""
    s = strip_replacement_chars(text)
    if "=" not in s or not _FORMULA_RE.search(s):
        return False
    density = sum(1 for c in s if c in _FORMULA_CHARS)
    return density >= 2


def is_prose_text(text: str) -> bool:
    """True if `text` looks like prose, not math/symbols/table noise."""
    s = strip_replacement_chars(text)
    if not s.strip():
        return False
    if letter_ratio(s) < MIN_LETTER_RATIO:
        return False
    if has_math_run(s):
        return False
    if has_formula_shape(s):
        return False
    return True


def is_reference_entry(sentence: str) -> bool:
    """True if `sentence` looks like a bibliography entry, not prose."""
    s = sentence.strip()
    return any(rx.search(s) for rx in _REFERENCE_ENTRY_RES)


# Sentences that open like a figure/table/equation caption, not prose.
_CAPTION_START_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Table|Equation|Eq\.?)\s*\d", re.I
)


def is_caption_start(text: str) -> bool:
    """True if `text` begins like "Figure 3:" / "Table 2." etc."""
    return bool(_CAPTION_START_RE.match(text.strip()))


def is_title_case_heading(text: str) -> bool:
    """True for short Title-Case fragments like section headings
    ("Applications of Attention in our Model")."""
    words = [
        w
        for w in re.findall(r"[A-Za-z]+", text)
        if w.lower() not in STOPWORDS and len(w) > 2
    ]
    if not (3 <= len(words) <= 10):
        return False
    capitalized = sum(1 for w in words if w[:1].isupper())
    return capitalized / len(words) >= 0.8


# A line that looks like a bibliography entry (used to confirm that a
# "References" heading really introduces a reference list).
_REF_LINE_RES = [
    re.compile(p, re.I)
    for p in (
        r"^\s*\[\d{1,3}\]",
        r"\b(?:19|20)\d{2}\b",
        r"\bet\s+al\b",
        r"\bpp?\.\s*\d+",
        r"\b(?:In\s+Proceedings|Journal|Transactions|arXiv|CoRR)\b",
        r"\b(?:NeurIPS|ICLR|ICML|CVPR|ACL|EMNLP|NAACL|COLING|AAAI|IJCAI)\b",
    )
]


def _looks_like_ref_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and any(rx.search(s) for rx in _REF_LINE_RES)


def truncate_at_references(text: str) -> tuple[str, int]:
    """Cut `text` at a standalone References/Bibliography heading.

    A heading only counts when it is followed by enough lines that mostly
    look like bibliography entries — this avoids truncating on a passing
    mention, and works even when extraction fragments the entries into
    many short lines (which skews naive line-position checks).
    Returns (remaining_text, lines_dropped).
    """
    lines = text.split("\n")
    non_empty = [i for i, l in enumerate(lines) if l.strip()]
    for pos, i in enumerate(non_empty):
        if not _REFERENCES_HEADING_RE.match(lines[i].strip()):
            continue
        # cheap path: heading in the last ~40% of the document
        if i >= int(len(lines) * 0.6):
            return "\n".join(lines[:i]).rstrip(), len(lines) - i
        # content path: heading followed by a run of entry-like lines
        following = [
            lines[j] for j in non_empty[pos + 1 : pos + 16]
        ]
        if len(following) < 5:
            continue
        entry_like = sum(1 for l in following if _looks_like_ref_line(l))
        if entry_like / len(following) >= 0.4:
            return "\n".join(lines[:i]).rstrip(), len(lines) - i
    return text, 0


T = TypeVar("T")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, merging tiny fragments back together.

    Paragraph breaks (blank lines) are hard boundaries: sentences never
    merge across them, so separately-positioned blocks can't glue together.
    """
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        flat = re.sub(r"\s+", " ", para).strip()
        if not flat:
            continue
        merged: list[str] = []
        for p in SENTENCE_SPLIT.split(flat):
            p = p.strip()
            if not p:
                continue
            if merged and len(p.split()) < 4 and not p.endswith((".", "!", "?")):
                merged[-1] += " " + p
            else:
                merged.append(p)
        out.extend(s for s in merged if len(s.split()) >= 3)
    return out


def content_words(text: str) -> set[str]:
    """Lowercased content words (non-stopword, >2 chars) of `text`."""
    return {
        w.lower()
        for w in TOKEN_RE.findall(text)
        if w.lower() not in STOPWORDS and len(w) > 2
    }


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedup_by_similarity(
    items: Iterable[T],
    key: Callable[[T], set[str]],
    threshold: float = DUPLICATE_THRESHOLD,
) -> list[T]:
    """Drop items whose `key(item)` word-set is too similar to an earlier one.

    Preserves input order — the first (most important) occurrence wins.
    """
    kept: list[T] = []
    kept_keys: list[set[str]] = []
    for item in items:
        words = key(item)
        if any(jaccard(words, seen) >= threshold for seen in kept_keys):
            continue
        kept.append(item)
        kept_keys.append(words)
    return kept


def term_weights(text: str) -> dict[str, float]:
    """Normalized term-frequency weights for a document's content words."""
    words = [w.lower() for w in TOKEN_RE.findall(text)]
    content = [w for w in words if w not in STOPWORDS and len(w) > 2]
    if not content:
        return {}
    df = Counter(content)
    max_tf = max(df.values())
    return {t: c / max_tf for t, c in df.items()}
