"""
nlp/sentences.py
-----------------
Small, dependency-free sentence splitter used by the chunker, the
generation pipeline AND (copied verbatim) the Colab training script, so
the model is trained on the same kind of context windows it sees at
inference time.

NOTE: colab_training/finetune_flan_t5.py contains an identical copy of
split_sentence_spans(). Keep the two in sync (a unit test checks this).
"""

import re

# Words that end with a period but do NOT end a sentence.
_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "fig", "eq", "dr", "mr", "mrs", "ms", "prof",
    "no", "approx", "inc", "ltd", "co", "st", "al", "cf", "viz", "sec", "vol",
}

# A candidate boundary: sentence punctuation, whitespace, then something
# that looks like the start of a new sentence.
_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=["\'(\[]?[A-Z0-9])')


def split_sentence_spans(text):
    """Returns a list of (start, end) character offsets, one per sentence."""
    spans = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        end = match.start()
        chunk = text[start:end]
        last_word = chunk.split()[-1].lower().rstrip(".") if chunk.split() else ""
        # Don't split after abbreviations ("e.g.") or single-letter initials ("J.")
        if last_word in _ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
            continue
        spans.append((start, end))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def split_sentences(text):
    """Splits `text` into a list of stripped sentence strings."""
    return [text[s:e].strip() for s, e in split_sentence_spans(text)]


def chunk_sentences(chunk_text):
    """
    Returns the sentences of a stored Chunk. New-style chunks keep one
    sentence per line (so boundaries are exact); old-style chunks
    (single paragraph) fall back to the regex splitter.
    """
    if "\n" in chunk_text:
        return [s.strip() for s in chunk_text.split("\n") if s.strip()]
    return split_sentences(chunk_text)
