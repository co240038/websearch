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
