"""
nlp/extractor.py
-----------------
Extracts raw text from an uploaded file. Uses:
  - PyMuPDF          as the primary PDF extractor (fast, good layout handling)
  - pdfplumber       as a fallback if PyMuPDF returns suspiciously little text
                      (some PDFs are extracted better by one library than the other)
  - python-docx      for .docx
  - python-pptx      for .pptx (slide by slide, including tables and groups)
  - plain read()     for .txt
"""

import pymupdf            # PyMuPDF (the 'fitz' module name is deprecated)
import pdfplumber
import docx               # python-docx
from pptx import Presentation             # python-pptx
from pptx.enum.shapes import MSO_SHAPE_TYPE


def extract_text(file_path: str, file_type: str) -> str:
    """
    Dispatch to the right extractor based on file_type ('pdf' | 'docx' | 'txt').
    Returns the raw extracted text (not yet cleaned).
    """
    file_type = file_type.lower()

    if file_type == "pdf":
        return _extract_pdf(file_path)
    elif file_type == "docx":
        return _extract_docx(file_path)
    elif file_type == "pptx":
        return _extract_pptx(file_path)
    elif file_type == "txt":
        return _extract_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")


def _extract_pdf(file_path: str) -> str:
    # --- Primary: PyMuPDF ---
    text_parts = []
    with pymupdf.open(file_path) as pdf:
        for page in pdf:
            text_parts.append(page.get_text())
    text = "\n".join(text_parts).strip()

    # --- Fallback: pdfplumber, only if PyMuPDF got very little text ---
    # (this happens with some PDFs that have unusual encodings/fonts)
    if len(text) < 50:
        text_parts = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
        text = "\n".join(text_parts).strip()

    return text


def _extract_docx(file_path: str) -> str:
    document = docx.Document(file_path)
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]

    # Also pull text out of any tables in the document
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paragraphs.append(cell.text)

    return "\n".join(paragraphs)


def _extract_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _shape_texts(shape):
    """Yields text lines from a shape, recursing into groups and tables."""
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in shape.shapes:
            yield from _shape_texts(child)
        return
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            for cell in row.cells:
                for line in cell.text.split("\n"):
                    if line.strip():
                        yield line
        return
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        for paragraph in shape.text_frame.paragraphs:
            text = "".join(run.text for run in paragraph.runs).strip()
            if text:
                yield text


def _extract_pptx(file_path: str) -> str:
    """One block of lines per slide; blank line between slides."""
    presentation = Presentation(file_path)
    slides = []
    for slide in presentation.slides:
        lines = []
        for shape in slide.shapes:
            lines.extend(_shape_texts(shape))
        if lines:
            slides.append("\n".join(lines))
    return "\n\n".join(slides)
