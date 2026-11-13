"""
nlp/cleaner.py
---------------
Normalizes raw extracted text (especially slide-style PDFs/PPTX, which
are full of bullets, headings and page numbers) into clean sentence
units, ONE PER LINE:

  - strips bullet glyphs and numbering ("•", "▪", "1.", "a)")
  - removes page numbers / "Slide 3" / separator lines
  - re-joins hyphenated and wrapped lines
  - drops tiny heading-like lines (<= 3 words, no punctuation)
  - makes sure every kept line ends with sentence punctuation, so the
    sentence splitter and question generator treat it as a full unit
"""

import re

_BULLETS = re.compile(r"^\s*(?:[\u2022\u25AA\u25CF\u25E6\u2023\u25A0\u25A1\u2013\u2014\-\*\u00B7\u27A2\u2192\u2713\uf0b7\uf0a7]+|\(?\d{1,2}[\.\)]|\(?[a-zA-Z][\.\)])\s+")
_NOISE_LINE = re.compile(r"^(?:page\s*\d+(?:\s*of\s*\d+)?|slide\s*\d+|\d+|[-_=\s]+)$", re.IGNORECASE)
_HEADING = re.compile(r"^(?:unit|chapter|module|lecture|section|topic|part|week)\s*[\dIVX]+\b", re.IGNORECASE)
_SENTENCE_END = (".", "!", "?")
_TERMINAL = (".", "!", "?", ":", ";")


def _is_bare_heading(line: str) -> bool:
    """
    True only for an actual standalone heading ('Unit 1: Information
    Systems', 'Chapter 5'), never for a real sentence that merely starts
    with the same word ('Chapter 5 covers memory management.'). The
    distinguishing signal is sentence-ending punctuation: real sentences
    almost always have it, bare headings almost never do.
    """
    return bool(_HEADING.match(line)) and not line.rstrip().endswith(_SENTENCE_END)


def clean_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", raw_text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"-\n(?=[a-z])", "", text)          # "informa-\ntion" -> "information"

    units = []
    for raw_line in text.split("\n"):
        line = _BULLETS.sub("", raw_line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line or _NOISE_LINE.match(line) or _is_bare_heading(line):
            continue

        # Wrapped line: previous unit had no terminal punctuation and this
        # line continues in lowercase -> glue them together.
        if units and not units[-1].endswith(_TERMINAL) and line[0].islower():
            units[-1] = f"{units[-1]} {line}"
            continue
        units.append(line)

    cleaned = []
    for unit in units:
        words = unit.split()
        if len(words) <= 3 and not unit.endswith(_TERMINAL):
            continue                                   # heading / label
        if not unit.endswith(_TERMINAL):
            unit += "."
        cleaned.append(unit)

    return "\n".join(cleaned)
