"""Tokenizer: raw text -> normalized term list."""

from __future__ import annotations

import re
from collections import Counter

# Unicode-aware: keeps letters/numbers from any script, splits on everything else.
TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)

# Conservative English stopword list. We keep it small — aggressive stopword
# removal hurts search quality for short queries.
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i in is it"
    " its of on or she that the their they this to was were will with you"
    " we our us not no do does did can could should would may might than"
    " then so such into over under again further once here there when where"
    " why how all any both each few more most other some only own same very"
    " just about above below between through during before after up down out"
    " off too now".split()
)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase, split on non-word chars, optionally drop stopwords."""
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def term_frequencies(text: str, remove_stopwords: bool = True) -> Counter:
    return Counter(tokenize(text, remove_stopwords))
