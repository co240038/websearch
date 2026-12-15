"""Tests for prose-quality gates: math garbage, references, citations."""

import io

import pytest

from websearch.document.keypoints import analyze_text, extract_key_points
from websearch.document.pipeline import analyze_pdf
from websearch.text.text_utils import (
    is_prose_text,
    is_reference_entry,
    split_sentences,
    truncate_at_references,
)

try:
    from fpdf import FPDF

    HAVE_FPDF = True
except ImportError:
    HAVE_FPDF = False

needs_fpdf = pytest.mark.skipif(not HAVE_FPDF, reason="fpdf2 not installed")


def _pdf_with_lines(lines: list[str]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in lines:
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


# ------------------------------------------------------------ prose gates


@pytest.mark.parametrize(
    "bad",
    [
        "x = = = y = = = z = = = w = = = v",
        "∑∫√∂∏ ≈≠≤≥ ±×÷ ∈∉ →← ⇒⇔",
        "12 34 56 78 90 12 34 56 78 90 12 34",
        "!!!! #### **** ---- #### !!!! ####",
        "",
    ],
)
def test_is_prose_text_rejects_non_prose(bad):
    assert not is_prose_text(bad)


@pytest.mark.parametrize(
    "good",
    [
        "The transformer architecture relies on self-attention mechanisms.",
        "Revenue grew 23% in 2020, driven by strong demand.",
        "We evaluate on three benchmarks with different metrics.",
    ],
)
def test_is_prose_text_accepts_prose(good):
    assert is_prose_text(good)


def test_strip_replacement_char_via_split():
    sentences = split_sentences("First good sentence here.\n\nBad � text.")
    assert any("�" in s for s in sentences)  # splitter keeps it...
    bullets = extract_key_points(
        "First good sentence about transformers here today.\n\n"
        "Bad � � � � � � � � text with symbols."
    )
    assert all("�" not in b for b in bullets)


# ------------------------------------------------------- reference entries


@pytest.mark.parametrize(
    "entry",
    [
        "Smith, J. Attention mechanisms. arXiv preprint arXiv:1706.03762, 2017.",
        "Vaswani, A. et al., 2020, Advances in neural information processing.",
        "Lee, K. In Proceedings of the Conference on Machine Learning, pp. 123-145.",
        "Kim, M. Journal of Machine Learning Research 21, 1-30, 2020.",
        "[12] Brown, T. Language models are few-shot learners. 2020.",
    ],
)
def test_is_reference_entry(entry):
    assert is_reference_entry(entry)


def test_is_reference_entry_negative():
    assert not is_reference_entry(
        "The model achieves state of the art results on benchmarks."
    )


def test_truncate_at_references():
    body = "\n\n".join(
        ["Real content paragraph one here."] * 8
        + ["References", "[1] Smith, J. et al., 2020, Some paper."]
    )
    kept, dropped = truncate_at_references(body)
    assert dropped > 0
    assert "References" not in kept
    assert "Some paper" not in kept


def test_truncate_at_references_ignores_early_heading():
    text = "References\n\n" + "\n\n".join(["Body sentence number %d here." % i for i in range(10)])
    kept, dropped = truncate_at_references(text)
    assert dropped == 0
    assert kept == text


def test_references_section_produces_no_bullets():
    text = "\n\n".join(
        [
            "Transformer models use attention to weigh token relevance.",
            "Self-attention computes representations within one sequence.",
            "Multi-head attention runs several attention functions in parallel.",
            "Positional encodings inject sequence order information.",
            "The encoder-decoder architecture handles sequence transduction.",
            "Layer normalization stabilizes training across deep stacks.",
            "Residual connections preserve gradient flow during optimization.",
            "The model was evaluated on machine translation benchmarks.",
            "BLEU scores improved substantially over prior recurrent models.",
            "Training used eight GPUs over several days of computation.",
            "References",
            "Vaswani, A. et al., 2020, Attention is all you need, NeurIPS.",
            "Bahdanau, D. In Proceedings of ICLR, pp. 1-15, 2015.",
        ]
    )
    result = analyze_text(text)
    assert result.references_dropped > 0
    for bullet in result.key_points:
        assert "Vaswani" not in bullet
        assert "Bahdanau" not in bullet
        assert "Proceedings" not in bullet
    assert "Vaswani" not in result.summary


# ------------------------------------------------------------- citations


def test_citation_list_fully_removed():
    bullets = extract_key_points(
        "Transformer models connect encoder and decoder through attention "
        "mechanisms [38, 2, 9]. This design improves translation quality."
    )
    assert bullets
    assert all("[38" not in b and "2, 9]" not in b for b in bullets)


def test_dangling_such_as_removed():
    text = (
        "In the following sections, we will describe the Transformer, "
        "motivate self-attention and discuss its advantages over models "
        "such as [17, 18] and. This sentence carries real content about "
        "the proposed architecture and its evaluation protocol."
    )
    bullets = extract_key_points(text)
    assert bullets
    for b in bullets:
        assert "such as" not in b.lower()
        assert not b.rstrip(".").endswith(("such as", "and", "or"))
        assert "[17" not in b and "18]" not in b


def test_semicolon_citation_group_removed():
    bullets = extract_key_points(
        "Prior work explored this direction (Smith and Lee 2019; Chen 2021) "
        "with mixed results. Our approach differs by using pure attention."
    )
    assert bullets
    assert all("Smith" not in b and "Chen" not in b for b in bullets)


def test_math_garbage_sentence_dropped():
    text = (
        "The attention mechanism computes weighted sums of values. "
        "q = k = Pdk = ∑∫√∂ = = = attention weights here. "
        "Residual connections help gradients flow through deep networks."
    )
    bullets = extract_key_points(text)
    assert all("=" not in b or b.count("=") < 3 for b in bullets)
    assert all("�" not in b for b in bullets)


def test_figure_caption_not_a_bullet():
    text = (
        "The architecture is shown in Figure 3 for clarity. "
        "Attention weights visualize which tokens the model focuses on. "
        "Training converged after several epochs of optimization."
    )
    bullets = extract_key_points(text)
    assert all(not b.startswith("Figure") for b in bullets)


# ------------------------------------------------- generated PDF (A1 path)


@needs_fpdf
def test_generated_pdf_math_and_references():
    data = _pdf_with_lines(
        [
            "Attention mechanisms allow models to focus on relevant tokens.",
            "Self-attention relates different positions within one sequence.",
            "Multi-head attention runs several attention functions in parallel.",
            "f(x) = = = g(y) = = = h(z) = = = result",
            "Residual connections preserve gradient flow in deep networks.",
            "Layer normalization stabilizes activations across the stack.",
            "The encoder maps input sequences to continuous representations.",
            "The decoder generates output tokens one at a time autoregressively.",
            "Positional encodings provide the model with sequence order.",
            "Training used the Adam optimizer with warmup learning rates.",
            "References",
            "Vaswani, A. et al., 2020, Attention is all you need, NeurIPS.",
            "Bahdanau, D. In Proceedings of ICLR, pp. 1-15, 2015.",
        ]
    )
    result = analyze_pdf(data, "paper.pdf")
    assert result.ok, result.error
    assert result.key_points, "expected at least one bullet"
    for bullet in result.key_points:
        assert "�" not in bullet
        assert "Vaswani" not in bullet
        assert "Bahdanau" not in bullet
        assert "f(x)" not in bullet and "g(y)" not in bullet
    assert all("Proceedings" not in b for b in result.key_points)
