"""
generation/definitions.py
---------------------------
Rule-based detection of definition sentences ("X is ...", "X refers to
...", "X means ..."). Lecture notes are full of them, and they make the
best flashcards: reliable, correctly worded, and needing no model at all.

  sentence : "Information is processed data that is meaningful and useful."
  term     : "Information"
  card     : Q "What is information?"   A <the full sentence>
  MCQ      : "Which of the following is described as: '<definition>'?"
             answer = the term, distractors = other terms from the document
"""

import re

_PATTERN = re.compile(
    r"^(?P<term>[^,;:]{2,70}?)\s+"
    r"(?P<verb>is defined as|are defined as|can be defined as|refers to|refer to|means|is|are)\s+"
    r"(?P<definition>.{12,300}?)[.!?]?$",
    re.IGNORECASE,
)

_BAD_TERM_START = {
    "it", "this", "that", "these", "those", "there", "he", "she", "they", "we", "you", "i",
    "which", "what", "when", "where", "who", "how", "why", "if", "however", "also", "then",
    "so", "because", "but", "and", "or", "here", "such", "some", "many", "most", "all",
}
_BAD_TERM_WORDS = {"that", "which", "because", "if", "when", "while", "although", "whether",
                   "can", "will", "should", "must", "may", "does", "do", "not"}
_BAD_DEF_START = (
    "important", "necessary", "essential", "critical", "crucial", "not ", "also", "one of",
    "very", "often", "usually", "sometimes", "the following", "as follows", "true", "false",
    "possible", "difficult", "easy", "available", "based on", "used in", "used for", "used by",
)
_ARTICLES = ("the ", "a ", "an ")


def _decapitalize(term: str) -> str:
    """
    Lower-case the first letter of a term for use mid-question, keeping
    acronyms/proper terms intact:  'Data' -> 'data', 'MIS' -> 'MIS',
    'A Management Information System (MIS)' -> 'a Management Information System (MIS)'.
    """
    low = term.lower()
    for art in _ARTICLES:
        if low.startswith(art):
            return art + term[len(art):]
    if len(term) > 1 and (term.isupper() or any(c.isupper() for c in term[1:])):
        return term
    return term[:1].lower() + term[1:]


def _strip_article(term: str) -> str:
    low = term.lower()
    for art in _ARTICLES:
        if low.startswith(art):
            return term[len(art):]
    return term


def _question(term: str, verb: str) -> str:
    t = _decapitalize(term)
    verb = verb.lower()
    if verb == "refers to":
        return f"What does {t} refer to?"
    if verb == "refer to":
        return f"What do {t} refer to?"
    if verb == "means":
        return f"What does {t} mean?"
    if verb in ("are", "are defined as"):
        return f"What are {t}?"
    return f"What is {t}?"


def find_definition(sentence: str):
    """Returns a dict describing the definition, or None if not a definition."""
    match = _PATTERN.match(sentence.strip())
    if not match:
        return None
    term = match.group("term").strip()
    verb = match.group("verb").strip()
    definition = match.group("definition").strip()

    words = term.split()
    if not 1 <= len(words) <= 7:
        return None
    if words[0].lower() in _BAD_TERM_START:
        return None
    if any(w.lower().strip("()") in _BAD_TERM_WORDS for w in words):
        return None
    if definition.lower().startswith(_BAD_DEF_START):
        return None
    if len(definition.split()) < (4 if verb.lower() in ("is", "are") else 3):
        return None

    short_term = _strip_article(term)
    short_term = short_term[:1].upper() + short_term[1:]
    return {
        "term": term,
        "short_term": short_term,          # used as the MCQ answer
        "verb": verb,
        "definition": definition,
        "question": _question(term, verb),
        "mcq_ok": len(short_term.split()) <= 5,
    }
