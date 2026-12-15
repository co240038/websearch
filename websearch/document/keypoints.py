"""Extractive key-point extraction from plain text.

Faithfulness guarantee: every bullet is a sentence (or verbatim clause)
taken directly from the source text — whitespace-normalized but never
paraphrased and never invented. If the document doesn't say it, it won't
appear in the output.

Scoring combines:
- term salience: words frequent in THIS document carry the topic
- position: earlier sentences tend to state main points
- concreteness: sentences with numbers/dates get a small boost
- diversity: near-duplicate sentences are skipped (shared Jaccard dedup)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..text.summarizer import summarize
from ..text.text_utils import (
    content_words,
    dedup_by_similarity,
    split_sentences,
    term_weights,
)
from ..text.tokenizer import STOPWORDS, TOKEN_RE

MIN_SENTENCE_WORDS = 6
MAX_BULLET_WORDS = 25
MAX_BULLET_CHARS = 400  # hard backstop; word cap is the real limit

# Clause boundaries preferred when trimming long bullets.
_CLAUSE_BOUNDARIES = ("; ", ": ", " which ", " that ", ", ")

# Academic noise stripped from bullets (verbatim claims stay intact).
_CITATION_RE = re.compile(
    r"\s*(?:\[\d+(?:[,\-\s]\d+)*\]"
    r"|\(\s*[A-Z][\w\-'.]+(?:\s+et\s+al\.?)?,?\s*\d{4}[a-z]?\s*\)"
    r"|\b[A-Z][\w\-'.]+\s+et\s+al\.?(?:\s*,?\s*(?:in\s+)?\d{4}[a-z]?)?"
    r"|\b(?:Figure|Fig\.?|Table|Equation|Eq\.)\s*\d+[a-zA-Z]?\b)"
)
_LEADING_FILLER_RE = re.compile(
    r"^\s*(?:However|In addition|Moreover|Furthermore|Additionally|"
    r"Also|In fact|Of course|Notably|Importantly|Interestingly),\s+",
    re.I,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)


@dataclass
class AnalysisResult:
    key_points: list[str] = field(default_factory=list)
    summary: str = ""
    formatted: str = ""

    def render(self) -> str:
        summary = self.summary
        if summary and summary[0].islower():
            summary = summary[0].upper() + summary[1:]
        parts = ["**Key Points**", ""]
        parts += [f"- {p}" for p in self.key_points]
        parts += ["", "**Summary**", "", summary]
        self.formatted = "\n".join(parts)
        return self.formatted


def _strip_noise(sentence: str) -> str:
    """Remove citation markers, figure/table refs, leading filler —
    the remaining text is still verbatim source."""
    s = _LEADING_FILLER_RE.sub("", sentence.strip())
    s = _CITATION_RE.sub("", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;:")
    return s


def _mostly_noise(sentence: str) -> bool:
    """True if the sentence is mostly digits, symbols or URLs."""
    s = _URL_RE.sub(" ", sentence)
    tokens = [
        t.strip(".,;:()[]{}\"'") for t in s.split()
    ]
    tokens = [t for t in tokens if t]
    if not tokens:
        return True
    wordish = [t for t in tokens if re.search(r"[A-Za-z]", t)]
    return len(wordish) / len(tokens) < 0.5


def _trim_bullet(sentence: str) -> str:
    """Cap at MAX_BULLET_WORDS, cutting at a natural clause boundary.

    The result is always a verbatim prefix of the source sentence.
    """
    s = re.sub(r"\s+", " ", sentence).strip()
    words = s.split()
    if len(words) <= MAX_BULLET_WORDS and len(s) <= MAX_BULLET_CHARS:
        return _finish(s)

    # candidate cut: last clause boundary within the word cap
    cap_pos = 0
    word_i = 0
    for m in re.finditer(r"\S+", s):
        if word_i >= MAX_BULLET_WORDS:
            break
        word_i += 1
        cap_pos = m.end()
    head = s[:cap_pos]

    best = -1
    for sep in _CLAUSE_BOUNDARIES:
        idx = head.rfind(sep)
        if idx > best and idx > len(head) * 0.4:
            best = idx
    if best > 0:
        trimmed = head[:best].rstrip(" ,;:")
    else:
        trimmed = head.rstrip(" ,;:")
    return _finish(trimmed + "…")


def _finish(s: str) -> str:
    """Capitalize first letter; ensure the bullet ends cleanly."""
    s = s.strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".!?…":
        s += "."
    return s


def _score_sentences(sentences: list[str]) -> list[tuple[float, int, str]]:
    weights = term_weights(" ".join(sentences))
    scored = []
    n = len(sentences)
    for i, sent in enumerate(sentences):
        sent_words = [
            w.lower() for w in TOKEN_RE.findall(sent)
            if w.lower() not in STOPWORDS and len(w) > 2
        ]
        if len(sent_words) < 3:
            continue
        score = sum(weights.get(w, 0.0) for w in sent_words) / len(sent_words)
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
    sentences = split_sentences(text)
    candidates = []
    for s in sentences:
        cleaned = _strip_noise(s)
        if len(cleaned.split()) >= min_words and not _mostly_noise(cleaned):
            candidates.append(cleaned)
    if not candidates:
        # fall back to raw sentences if everything is short/noisy
        candidates = [
            _strip_noise(s) or s
            for s in sentences
        ][:max_points] or [text.strip()[:MAX_BULLET_CHARS]]

    scored = _score_sentences(candidates)
    scored.sort(key=lambda x: x[0], reverse=True)

    # dedup near-duplicates in score order, then present in document order
    unique = dedup_by_similarity(scored, lambda t: content_words(t[2]))
    chosen = sorted(unique[:max_points], key=lambda x: x[1])
    return [_trim_bullet(s) for _, _, s in chosen]


def analyze_text(text: str, max_points: int = 7) -> AnalysisResult:
    """Full text -> key points + whole-document summary + formatted output."""
    result = AnalysisResult()
    result.key_points = extract_key_points(text, max_points=max_points)
    result.summary = summarize(text, n_sentences=3, max_words=80)
    result.render()
    return result
