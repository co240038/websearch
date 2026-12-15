from websearch.document.cleanup import clean_pages, _is_page_number, _norm_key


def test_nfkc_normalizes_ligatures_and_quotes():
    text = "The ﬁnal ﬂag — it’s a test…"
    result = clean_pages([text])
    assert "ﬁ" not in result.text and "ﬂ" not in result.text
    assert "’" not in result.text  # smart quote -> straight
    assert " " not in result.text  # nbsp gone


def test_hyphenation_rejoin():
    # word broken across a line break, lowercase continuation
    result = clean_pages(["This is informa-\ntion about the topic."])
    assert "information" in result.text
    assert "informa- tion" not in result.text and "informa-\ntion" not in result.text


def test_hyphenation_preserves_real_hyphens():
    # uppercase after break => keep the hyphen (real hyphenated word)
    result = clean_pages(["a well-\nKnown fact about topics."])
    assert "well-Known" in result.text or "well- Known" in result.text


def test_wrapped_lines_joined():
    result = clean_pages(["This is a long sentence that\nwraps across lines\nof the page."])
    assert "wraps across lines of the page" in result.text


def test_repeated_header_removed():
    header = "Annual Report on Climate Policy"
    pages = [
        f"{header}\n\nPage one body text about emissions and policy.",
        f"{header}\n\nPage two body text about renewable targets.",
        f"{header}\n\nPage three body text about adaptation funding.",
    ]
    result = clean_pages(pages)
    # header appears once per page input but should be removed entirely
    # (it sits at the top edge of every page)
    assert result.text.lower().count("annual report on climate policy") == 0
    assert "emissions" in result.text and "renewable" in result.text


def test_page_numbers_removed():
    pages = [
        "Chapter One\n\nSome real content here.\n\n1",
        "Chapter One\n\nMore real content here.\n\n2",
        "Chapter One\n\nEven more content.\n\n3",
    ]
    result = clean_pages(pages)
    assert result.page_numbers_removed >= 3
    # standalone digits should not appear as their own lines
    for line in result.text.split("\n"):
        assert line.strip() not in {"1", "2", "3"}


def test_single_page_no_header_detection():
    # with one page, nothing counts as "repeated"
    result = clean_pages(["Just one page of text about something interesting."])
    assert "something interesting" in result.text


def test_is_page_number():
    assert _is_page_number("12")
    assert _is_page_number("Page 4")
    assert _is_page_number("- 7 -")
    assert not _is_page_number("iv")  # ambiguous with words; not treated as PN
    assert not _is_page_number("This is a sentence.")
    assert not _is_page_number("2020 was a good year for profits.")


def test_norm_key_ignores_digits():
    assert _norm_key("Report 2024") == _norm_key("report 1999")
