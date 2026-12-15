"""Extractive article summarization.

No ML, no external API — classic extractive approach:

1. Split content into sentences (shared splitter in text_utils).
2. Score each sentence by the summed frequency of its non-stopword terms
   (terms frequent in the document are assumed topically important),
   normalized by sentence length to avoid bias toward long sentences.
3. Add a position bonus: ledes (opening sentences) tend to summarize well.
4. Drop near-duplicate sentences (shared Jaccard dedup), then return the
   top-K in their ORIGINAL order so the summary reads coherently.

Limitations: extractive summaries can be choppy and miss nuance; they work
best on well-structured articles.
"""

from __future__ import annotations

from ..text.text_utils import (
    content_words,
    dedup_by_similarity,
    is_caption_start,
    is_prose_text,
    is_reference_entry,
    is_title_case_heading,
    split_sentences,
    term_weights,
)
from .tokenizer import STOPWORDS, TOKEN_RE

# Backwards-compatible alias: tests and older callers use _sentences.
_sentences = split_sentences


def _score_sentences(sentences: list[str]) -> list[tuple[float, int, str]]:
    weights = term_weights(" ".join(sentences))
    scored = []
    n = len(sentences)
    for i, sent in enumerate(sentences):
        sent_words = [
            w.lower() for w in TOKEN_RE.findall(sent)
            if w.lower() not in STOPWORDS and len(w) > 2
        ]
        if not sent_words:
            continue
        score = sum(weights.get(w, 0.0) for w in sent_words) / len(sent_words)
        pos_bonus = 0.15 * max(0.0, 1.0 - i / max(1, n * 0.2))
        scored.append((score + pos_bonus, i, sent))
    return scored


def summarize(
    text: str,
    n_sentences: int = 3,
    max_words: int = 80,
) -> str:
    """Return an extractive summary of `text`."""
    sentences = [
        s
        for s in split_sentences(text)
        if is_prose_text(s)
        and not is_reference_entry(s)
        and not is_caption_start(s)
        and not is_title_case_heading(s)
    ]
    if not sentences:
        return ""
    if len(sentences) <= n_sentences:
        # still dedup: repeated source content must not repeat in output
        unique = dedup_by_similarity(sentences, content_words)
        return " ".join(unique)[: max_words * 8]

    scored = _score_sentences(sentences)
    scored.sort(key=lambda x: x[0], reverse=True)

    # Dedup near-duplicates among the top candidates (highest-scoring wins),
    # allow backfill from lower-ranked distinct sentences, then present
    # survivors in document order.
    candidates = scored[: n_sentences * 3]
    unique = dedup_by_similarity(candidates, lambda t: content_words(t[2]))
    chosen = sorted(unique[:n_sentences], key=lambda x: x[1])

    summary = " ".join(s for _, _, s in chosen)
    while len(summary.split()) > max_words and len(chosen) > 1:
        chosen = chosen[:-1]
        summary = " ".join(s for _, _, s in chosen)
    return summary
