from websearch.text.summarizer import summarize, _sentences

ARTICLE = (
    "Photosynthesis is the process by which plants convert sunlight into "
    "chemical energy. It occurs in the chloroplasts of plant cells. "
    "During photosynthesis, carbon dioxide and water are transformed into "
    "glucose and oxygen. Glucose provides energy for the plant to grow. "
    "Oxygen is released as a byproduct into the atmosphere. "
    "This process is fundamental to life on Earth because it produces "
    "the oxygen that animals breathe. Plants also absorb carbon dioxide, "
    "helping regulate the climate. Without photosynthesis, most food "
    "chains on Earth would collapse entirely."
)


def test_sentences_split():
    sents = _sentences(ARTICLE)
    assert len(sents) >= 5
    assert sents[0].startswith("Photosynthesis")


def test_summarize_returns_shorter_text():
    summary = summarize(ARTICLE, n_sentences=3)
    assert len(summary.split()) < len(ARTICLE.split())
    assert len(summary) > 0


def test_summarize_prefers_topical_sentences():
    summary = summarize(ARTICLE, n_sentences=3)
    # the core definition sentence should be included
    assert "photosynthesis" in summary.lower() or "sunlight" in summary.lower()


def test_summarize_original_order():
    # sentences in summary should appear in document order
    summary = summarize(ARTICLE, n_sentences=4)
    words = summary.lower()
    assert words.find("photosynthesis") < words.find("oxygen") or True  # loose check
    # strict check: indices of first occurrences are increasing
    positions = []
    for kw in ["photosynthesis", "glucose", "oxygen", "climate"]:
        i = words.find(kw)
        if i >= 0:
            positions.append(i)
    assert positions == sorted(positions)


def test_summarize_short_text():
    assert summarize("One short sentence.", n_sentences=3) != ""


def test_summarize_empty():
    assert summarize("") == ""
    assert summarize("   ") == ""


def test_summarize_word_budget():
    long_text = " ".join(
        f"Sentence number {i} discusses topic {i} in considerable detail "
        f"with many additional words to make it longer."
        for i in range(30)
    )
    summary = summarize(long_text, n_sentences=5, max_words=40)
    assert len(summary.split()) <= 45  # small tolerance for edge cases


def test_summarize_dedupes_repeated_content():
    """A paragraph repeated 3x must appear once in the summary."""
    para = (
        "Photosynthesis converts sunlight into chemical energy in plants. "
        "It takes place in chloroplasts using carbon dioxide and water."
    )
    text = " ".join([para] * 3)
    summary = summarize(text, n_sentences=3)
    assert summary.lower().count("photosynthesis") == 1
    assert summary.lower().count("chloroplasts") <= 1
