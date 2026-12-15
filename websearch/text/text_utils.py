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

T = TypeVar("T")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, merging tiny fragments back together."""
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    parts = SENTENCE_SPLIT.split(flat)
    merged: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if merged and len(p.split()) < 4 and not p.endswith((".", "!", "?")):
            merged[-1] += " " + p
        else:
            merged.append(p)
    return [s for s in merged if len(s.split()) >= 3]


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
