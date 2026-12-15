"""Extractive key-point extraction from plain text.

Faithfulness guarantee: every bullet is a sentence (or verbatim clause)
taken directly from the source text — whitespace-normalized but never
paraphrased and never invented. If the document doesn't say it, it won't
appear in the output.

Scoring combines:
- term salience: words frequent in THIS document carry the topic
- position: earlier sentences tend to state main points
- concreteness: sentences with numbers/dates get a small boost
- diversity: near-duplicate sentences are skipped (Jaccard on content words)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from ..text.summarizer import _sentences, summarize
from ..text.tokenizer import STOPWORDS, TOKEN_RE

MIN_SENTENCE_WORDS = 6
MAX_BULLET_CHARS = 320
JACCARD_DUP_THRESHOLD = 0.7


@dataclass
class AnalysisResult:
    key_points: list[str] = field(default_factory=list)
    summary: str = ""
    formatted: str = ""

    def render(self) -> str:
        parts = ["**Key Points**", ""]
        parts += [f"- {p}" for p in self.key_points]
        parts += ["", "**Summary**", "", self.summary]
        self.formatted = "\n".join(parts)
        return self.formatted


def _content_words(text: str) -> set[str]:
    return {
        w.lower()
        for w in TOKEN_RE.findall(text)
        if w.lower() not in STOPWORDS and len(w) > 2
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _trim_bullet(sentence: str) -> str:
    """Keep bullets readable: collapse whitespace, cap length verbatim."""
    s = re.sub(r"\s+", " ", sentence).strip()
    if len(s) <= MAX_BULLET_CHARS:
        return s
    # cut at the last clause boundary before the cap; still verbatim text
    cut = s[:MAX_BULLET_CHARS]
    for sep in ("; ", ": ", ", "):
        idx = cut.rfind(sep)
        if idx > MAX_BULLET_CHARS // 2:
            return cut[:idx].rstrip(",;:") + "…"
    idx = cut.rfind(" ")
    return cut[:idx].rstrip(",;:") + "…"


def _score_sentences(sentences: list[str]) -> list[tuple[float, int, str]]:
    words = [w.lower() for w in TOKEN_RE.findall(" ".join(sentences))]
    content = [w for w in words if w not in STOPWORDS and len(w) > 2]
    if not content:
        return [(0.0, i, s) for i, s in enumerate(sentences)]

    df = Counter(content)
    max_tf = max(df.values())
    term_weight = {t: c / max_tf for t, c in df.items()}

    scored = []
    n = len(sentences)
    for i, sent in enumerate(sentences):
        sent_words = [
            w.lower() for w in TOKEN_RE.findall(sent)
            if w.lower() not in STOPWORDS and len(w) > 2
        ]
        if len(sent_words) < 3:
            continue
        score = sum(term_weight.get(w, 0.0) for w in sent_words) / len(sent_words)
        # position bonus decays over the first ~25% of the document
        pos = 0.12 * max(0.0, 1.0 - i / max(1, n * 0.25))
        # concreteness bonus: digits (numbers, dates, stats)
        concrete = 0.05 if re.search(r"\d", sent) else 0.0
        scored.append((score + pos + concrete, i, sent))
    return scored


def extract_key_points(
    text: str,
    max_points: int = 7,
    min_words: int = MIN_SENTENCE_WORDS,
) -> list[str]:
    """Return up to `max_points` faithful bullet strings from `text`."""
    sentences = _sentences(text)
    candidates = [
        s for s in sentences if len(s.split()) >= min_words
    ]
    if not candidates:
        # fall back to raw sentences if everything is short
        candidates = sentences or [text.strip()[:MAX_BULLET_CHARS]]

    scored = _score_sentences(candidates)
    scored.sort(key=lambda x: x[0], reverse=True)

    chosen: list[tuple[int, str]] = []
    chosen_words: list[set[str]] = []
    for _, i, sent in scored:
        words = _content_words(sent)
        if any(_jaccard(words, w) > JACCARD_DUP_THRESHOLD for w in chosen_words):
            continue
        chosen.append((i, _trim_bullet(sent)))
        chosen_words.append(words)
        if len(chosen) >= max_points:
            break

    # return in document order for a natural reading flow
    chosen.sort(key=lambda x: x[0])
    return [s for _, s in chosen]


def analyze_text(text: str, max_points: int = 7) -> AnalysisResult:
    """Full text -> key points + whole-document summary + formatted output."""
    result = AnalysisResult()
    result.key_points = extract_key_points(text, max_points=max_points)
    result.summary = summarize(text, n_sentences=3, max_words=80)
    result.render()
    return result
