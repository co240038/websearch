# PDF key points

Upload a PDF, get its most important points as a bulleted list, followed by
a concise summary of the whole document.

```
PDF → text extraction (pypdf) → sentence scoring → bullets + summary
```

## Features

- Two extraction engines: **PyMuPDF** (optional — reading-order aware,
  two-column detection, OCR) with automatic **pypdf** fallback
- Text cleanup: Unicode normalization (ligatures, smart quotes, nbsp),
  hyphenation repair, header/footer and page-number removal
- Key points are **extractive**: every bullet is built from verbatim
  source sentences — citation markers and filler are stripped, but no
  claim is ever invented
- Consistent output format: bulleted key points first, then a summary section
- Per-page reporting: pages with no extractable text are called out
- Optional **OCR** for scanned PDFs via Tesseract (graceful degradation
  with install instructions when unavailable)
- Download results as Markdown

## Run locally

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload a PDF.

## Deploy

Built for [Streamlit Community Cloud](https://share.streamlit.io):

1. Push this repo to GitHub.
2. In Streamlit Cloud, pick the repo, set **Main file path** to `app.py`.
3. Requirements are already in `requirements.txt` (`pypdf`, `streamlit`).

> Vercel is possible but a poor fit: it would need a serverless Python
> function plus a separate frontend, since Streamlit apps can't run on
> Vercel's static/serverless model. The core pipeline in
> `websearch/document/` is framework-agnostic if you want to wrap it in
> FastAPI later.

## Optional: better extraction + OCR

The app works fully offline with just `requirements.txt`. For layout-aware
extraction (two-column reading order) and OCR of scanned pages:

```powershell
pip install -r requirements-ocr.txt
# OCR also needs the Tesseract binary:
#   Windows: https://github.com/UB-Mannheim/tesseract/wiki
#   macOS:   brew install tesseract
#   Linux:   apt install tesseract-ocr
```

Without these, scanned pages are still reported clearly and the app never
crashes.

## How it works

| Module | Purpose |
|---|---|
| `websearch/document/pdf.py` | Text extraction: PyMuPDF block-sorted reading order (optional) → pypdf fallback; per-page text detection; optional Tesseract OCR; encrypted/invalid PDF errors |
| `websearch/document/cleanup.py` | NFKC normalization, hyphenation repair, line joining, repeated header/footer + page-number removal |
| `websearch/document/keypoints.py` | Sentence scoring (term salience × position × concreteness), dedup, noise stripping, clause-boundary trimming, bullet formatting |
| `websearch/document/pipeline.py` | `analyze_pdf(bytes)` → `PdfAnalysis` (key points, summary, formatted output, warnings) |
| `websearch/text/text_utils.py` | Shared sentence splitter, content words, Jaccard similarity, dedup |
| `websearch/text/summarizer.py` | Extractive sentence summarizer with near-duplicate removal |
| `websearch/text/tokenizer.py` | Unicode-aware tokenizer + stopword list |
| `app.py` | Streamlit UI |

### Key-point scoring

Each candidate sentence is scored by the mean normalized frequency of its
content words in the document (words frequent in *this* doc carry the
topic), plus a decaying position bonus for early sentences and a small
boost for sentences containing numbers. Near-duplicate sentences
(Jaccard > 0.7 on content words) are skipped so bullets cover distinct
points. Bullets are returned in document order.

### Faithfulness

Bullets are verbatim source sentences (whitespace-normalized, optionally
trimmed at a clause boundary with `…`). Nothing is paraphrased or
invented — if the PDF doesn't say it, it won't appear.

## Tests

```powershell
pip install pytest fpdf2
python -m pytest tests/
```

Tests generate real PDFs with `fpdf2` and cover extraction, multi-page
files, blank pages, invalid/encrypted input, bullet faithfulness, and the
end-to-end pipeline.

## Limitations

- **Scanned PDFs need OCR** — install `requirements-ocr.txt` + the
  Tesseract binary; OCR'd text is flagged as lower confidence.
- Header/footer detection is heuristic (line-position + repetition);
  unusual layouts may occasionally lose a genuine repeated line.
- Two-column detection uses a simple gutter heuristic — complex layouts
  (3+ columns, sidebars, floating figures) may interleave.
- Extractive summaries can be choppy on unusual writing styles.
- Very large PDFs may be slow; text extraction is the bottleneck.
