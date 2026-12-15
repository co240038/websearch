"""Extractive article summarization.

No ML, no external API — classic extractive approach:

1. Split content into sentences.
2. Score each sentence by the summed frequency of its non-stopword terms
   (terms frequent in the document are assumed topically important),
   normalized by sentence length to avoid bias toward long sentences.
3. Add a position bonus: ledes (opening sentences) tend to summarize well.
4. Return the top-K sentences in their ORIGINAL order (not score order),
   so the summary reads coherently.

Limitations: extractive summaries can be choppy and miss nuance; they work
best on well-structured articles. This is a feature, not a bug — it keeps
the project dependency-free and explainable.
"""

from __future__ import annotations

import re
from collections import Counter

from .tokenizer import STOPWORDS, TOKEN_RE

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])")


def _sentences(text: str) -> list[str]:
    # normalize newlines to spaces first — extracted content uses \n as
    # block separators, not sentence boundaries
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    parts = SENTENCE_SPLIT.split(flat)
    # merge tiny fragments (e.g. "U.S." splits) back if < 4 words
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


def summarize(text: str, n_sentences: int = 3, max_words: int = 80) -> str:
    """Return an extractive summary of `text`."""
    sentences = _sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= n_sentences:
        return " ".join(sentences)[: max_words * 8]

    # document term frequencies (salience signal)
    words = [w.lower() for w in TOKEN_RE.findall(text)]
    content_words = [w for w in words if w not in STOPWORDS and len(w) > 2]
    if not content_words:
        return " ".join(sentences[:n_sentences])
    df = Counter(content_words)
    # normalize: how distinctive is each term in this doc?
    max_tf = max(df.values())
    term_weight = {t: c / max_tf for t, c in df.items()}

    scored = []
    for i, sent in enumerate(sentences):
        sent_words = [
            w.lower() for w in TOKEN_RE.findall(sent)
            if w.lower() not in STOPWORDS and len(w) > 2
        ]
        if not sent_words:
            continue
        # mean term weight per content word — length-normalized
        score = sum(term_weight.get(w, 0.0) for w in sent_words) / len(sent_words)
        # position bonus: first ~20% of sentences get up to +0.15
        pos_bonus = 0.15 * max(0.0, 1.0 - i / max(1, len(sentences) * 0.2))
        scored.append((score + pos_bonus, i, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(scored[:n_sentences], key=lambda x: x[1])  # original order

    summary = " ".join(s for _, _, s in chosen)
    # enforce word budget by trimming whole sentences from the end
    while len(summary.split()) > max_words and len(chosen) > 1:
        chosen = chosen[:-1]
        summary = " ".join(s for _, _, s in chosen)
    return summary
