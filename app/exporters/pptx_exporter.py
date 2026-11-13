"""
exporters/pptx_exporter.py
----------------------------
Exports flashcards and quizzes as PowerPoint (.pptx) decks with
python-pptx (free, open-source). 16:9 slides, one idea per slide:

  Flashcard deck : title slide, then for each card a QUESTION slide
                   followed by its ANSWER slide (click through in class).
  Quiz deck      : title slide, one slide per question (options listed),
                   then ANSWER KEY slides at the end.
"""

from io import BytesIO

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(0x1F, 0x2A, 0x44)
BLUE = RGBColor(0x0D, 0x6E, 0xFD)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF4, 0xF6, 0xFA)
GREY = RGBColor(0x5F, 0x6B, 0x7A)
GREEN = RGBColor(0x19, 0x87, 0x54)


def _new_deck():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    return prs


def _background(slide, prs, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _textbox(slide, left, top, width, height, text, size, color, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for i, line in enumerate(str(text).split("\n")):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = align
        run = para.add_run()
        run.text = line
        run.font.size, run.font.bold = Pt(size), bold
        run.font.color.rgb = color
        run.font.name = "Calibri"
    return box


def _fit(text, big=40, small=24, limit=140):
    """Smaller font for longer text so it stays inside the slide."""
    n = len(str(text))
    return big if n <= 60 else small if n > limit * 2 else int(big - (big - small) * (n - 60) / (limit * 2 - 60))


def _title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _background(slide, prs, NAVY)
    _textbox(slide, 0.8, 2.4, 11.7, 1.6, title, 44, WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    _textbox(slide, 0.8, 4.1, 11.7, 1.0, subtitle, 22, RGBColor(0xB8, 0xC4, 0xDA))
    return slide


def flashcards_to_pptx(document_name, flashcards) -> BytesIO:
    prs = _new_deck()
    _title_slide(prs, f"Flashcards: {document_name}", f"{len(flashcards)} cards \u2022 AI Flashcard & Quiz Generator")
    for n, card in enumerate(flashcards, 1):
        q = prs.slides.add_slide(prs.slide_layouts[6])
        _background(q, prs, LIGHT)
        _textbox(q, 0.8, 0.5, 11.7, 0.6, f"QUESTION {n} of {len(flashcards)}", 18, BLUE, bold=True)
        _textbox(q, 0.8, 1.5, 11.7, 4.8, card.question, _fit(card.question), NAVY, bold=True,
                 anchor=MSO_ANCHOR.MIDDLE)

        a = prs.slides.add_slide(prs.slide_layouts[6])
        _background(a, prs, NAVY)
        _textbox(a, 0.8, 0.5, 11.7, 0.6, f"ANSWER {n}", 18, RGBColor(0x8F, 0xB8, 0xFF), bold=True)
        _textbox(a, 0.8, 1.3, 11.7, 3.6, card.answer, _fit(card.answer, 38, 22, 200), WHITE, bold=True,
                 anchor=MSO_ANCHOR.MIDDLE)
        if card.source_chunk_text:
            _textbox(a, 0.8, 5.3, 11.7, 1.6, f"Source: {card.source_chunk_text}", 16,
                     RGBColor(0xB8, 0xC4, 0xDA))
    buf = BytesIO()
    prs.save(buf)
    buf.seek(0)
    return buf


def quiz_to_pptx(title, questions) -> BytesIO:
    """questions: list of QuizQuestion model rows (or objects with the same attributes)."""
    prs = _new_deck()
    _title_slide(prs, title, f"{len(questions)} questions \u2022 Multiple choice & True/False")
    letters = "ABCD"
    for n, q in enumerate(questions, 1):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        _background(slide, prs, LIGHT)
        kind = "TRUE / FALSE" if q.question_type == "true_false" else "MULTIPLE CHOICE"
        _textbox(slide, 0.8, 0.4, 11.7, 0.5, f"Question {n} of {len(questions)}  \u2022  {kind}", 16, BLUE, bold=True)
        _textbox(slide, 0.8, 1.0, 11.7, 2.2, q.question_text, min(_fit(q.question_text, 32, 22, 180), 32),
                 NAVY, bold=True)
        options = q.get_choices() if q.question_type == "mcq" else ["True", "False"]
        for i, option in enumerate(options):
            label = f"{letters[i]}.  {option}" if q.question_type == "mcq" else option
            _textbox(slide, 1.1, 3.4 + i * 0.85, 11.2, 0.8, label, 24, GREY)

    # Answer key, 6 answers per slide
    per_slide = 6
    for start in range(0, len(questions), per_slide):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        _background(slide, prs, NAVY)
        _textbox(slide, 0.8, 0.4, 11.7, 0.6, "ANSWER KEY", 20, RGBColor(0x8F, 0xB8, 0xFF), bold=True)
        for j, q in enumerate(questions[start:start + per_slide]):
            _textbox(slide, 0.8, 1.2 + j * 0.95, 11.7, 0.9,
                     f"{start + j + 1}.  {q.correct_answer}", 22, WHITE)
    buf = BytesIO()
    prs.save(buf)
    buf.seek(0)
    return buf
