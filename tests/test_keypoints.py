from websearch.document.keypoints import analyze_text, extract_key_points

ARTICLE = """Photosynthesis is the process by which plants convert sunlight
into chemical energy. It occurs in the chloroplasts of plant cells. During
photosynthesis, carbon dioxide and water are transformed into glucose and
oxygen. Glucose provides energy for the plant to grow and develop. Oxygen
is released as a byproduct into the atmosphere. This process is
fundamental to life on Earth because it produces the oxygen that animals
breathe. Plants absorb roughly 120 gigatons of carbon per year through
photosynthesis. Without photosynthesis, most food chains on Earth would
collapse entirely because producers could not fix carbon."""


def test_key_points_returns_bullets():
    points = extract_key_points(ARTICLE)
    assert 3 <= len(points) <= 7
    assert all(len(p) > 20 for p in points)


def test_key_points_are_verbatim():
    """Every bullet must be (whitespace-normalized) source text."""
    import re
    flat = re.sub(r"\s+", " ", ARTICLE)
    for p in extract_key_points(ARTICLE):
        # strip trailing ellipsis added by trimming
        candidate = p.rstrip("…").strip()
        assert candidate in flat or flat.find(candidate[:60]) >= 0


def test_key_points_faithful_no_invention():
    """A document about cats must not produce bullets about dogs."""
    cat_doc = "Cats are wonderful pets. They purr when they are happy. " * 10
    points = extract_key_points(cat_doc)
    assert all("dog" not in p.lower() for p in points)


def test_analyze_text_format():
    result = analyze_text(ARTICLE)
    assert result.key_points
    assert result.summary
    assert "**Key Points**" in result.formatted
    assert "**Summary**" in result.formatted
    # bullets come before summary
    assert result.formatted.index("**Key Points**") < result.formatted.index("**Summary**")
    # every bullet line starts with '- '
    bullet_lines = [
        l for l in result.formatted.splitlines() if l.startswith("- ")
    ]
    assert len(bullet_lines) == len(result.key_points)


def test_short_text_still_works():
    result = analyze_text("This is a short document. It has only two sentences.")
    assert result.key_points or result.summary


ACADEMIC = (
    "Transformer architectures have revolutionized natural language "
    "processing since the introduction of the attention mechanism in "
    "2017 [12]. However, the computational cost of training large "
    "transformer models remains a significant barrier to entry for "
    "researchers without access to industrial-scale compute clusters "
    "(Smith et al., 2020). In addition, the quadratic complexity of "
    "self-attention with respect to sequence length limits the models' "
    "ability to process very long documents effectively. Recent work "
    "on sparse attention mechanisms, such as those proposed by "
    "Tay et al. in 2022, suggests promising directions for reducing "
    "this complexity while maintaining performance on downstream tasks "
    "like summarization and question answering. Figure 3 illustrates "
    "the trade-off between model size and accuracy across benchmarks."
)


def test_academic_bullets_under_cap():
    for p in extract_key_points(ACADEMIC, max_points=7):
        assert len(p.split()) <= 26  # 25 + tolerance


def test_academic_bullets_no_citations():
    for p in extract_key_points(ACADEMIC, max_points=7):
        assert "[12]" not in p
        assert "Smith" not in p and "et al" not in p
        assert "Figure 3" not in p


def test_academic_bullets_clean_edges():
    for p in extract_key_points(ACADEMIC, max_points=7):
        assert p[0].isupper()
        assert p[-1] in ".!?…"


def test_leading_fillers_stripped():
    doc = (
        "However, the results demonstrate clear statistical significance "
        "across all tested conditions and benchmarks. "
        "In addition, researchers noted consistent improvements in every "
        "single experimental configuration that was evaluated carefully."
    )
    points = extract_key_points(doc)
    assert all(not p.startswith("However") for p in points)
    assert all(not p.startswith("In addition") for p in points)


def test_numeric_noise_skipped():
    doc = (
        "2020 2021 2022 2023 2024 2025 were the years covered. "
        "The committee approved the new budget after lengthy debate "
        "and careful consideration of all available evidence."
    )
    points = extract_key_points(doc)
    assert all(not p.replace(" ", "").isdigit() for p in points)
