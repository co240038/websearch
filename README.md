# PDF key points

Upload a PDF, get its most important points as a bulleted list, followed by
a concise summary of the whole document.

```
PDF → text extraction (pypdf) → sentence scoring → bullets + summary
```

## Features

- Extracts selectable text from PDFs (scanned/image PDFs are reported
  clearly — OCR is not included)
- Key points are **extractive**: every bullet is a verbatim sentence from
  the document, so the output cannot invent claims the source doesn't make
- Consistent output format: bulleted key points first, then a summary section
- Per-page reporting: pages with no extractable text are called out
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

## How it works

| Module | Purpose |
|---|---|
| `websearch/document/pdf.py` | pypdf text extraction, per-page text detection, encrypted/invalid PDF errors |
| `websearch/document/keypoints.py` | Sentence segmentation, salience scoring (term frequency × position × concreteness), near-duplicate filtering, bullet trimming |
| `websearch/document/pipeline.py` | `analyze_pdf(bytes)` → `PdfAnalysis` (key points, summary, formatted output, warnings) |
| `websearch/text/summarizer.py` | Extractive sentence summarizer (term-weight × position scoring) |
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

- **Scanned PDFs / image-only pages yield no text** — reported as a clear
  error or per-page warning. OCR (e.g. `pytesseract`) would be needed.
- Extractive summaries can be choppy on unusual writing styles.
- Very large PDFs may be slow; text extraction is the bottleneck.
