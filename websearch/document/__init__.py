"""PDF text extraction and key-point analysis.

Pipeline:
    PDF bytes -> pypdf text extraction (per page)
             -> paragraph/sentence segmentation
             -> extractive key-point scoring
             -> formatted output: bullets, then summary
"""

from .pdf import extract_pdf_text
from .keypoints import analyze_text, AnalysisResult
from .pipeline import analyze_pdf

__all__ = ["extract_pdf_text", "analyze_text", "analyze_pdf", "AnalysisResult"]
