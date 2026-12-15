from websearch.text.tokenizer import tokenize, term_frequencies


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, WORLD! foo_bar 123") == ["hello", "world", "foo_bar", "123"]


def test_tokenize_punctuation_and_numbers():
    assert tokenize("don't stop believin'") == ["don", "t", "stop", "believin"]
    assert tokenize("version 3.14 released") == ["version", "3", "14", "released"]


def test_tokenize_unicode():
    assert tokenize("café naïve") == ["café", "naïve"]


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("!!! ???") == []


def test_stopwords_removed():
    tokens = tokenize("the cat and the dog are friends")
    assert "the" not in tokens and "and" not in tokens
    assert "cat" in tokens and "dog" in tokens


def test_stopwords_can_be_kept():
    tokens = tokenize("the cat", remove_stopwords=False)
    assert tokens == ["the", "cat"]


def test_term_frequencies_counts():
    tf = term_frequencies("python python python java")
    assert tf["python"] == 3
    assert tf["java"] == 1
