"""
nlp/chunker.py
---------------
Sentence-aware chunking. Instead of cutting every N words (which slices
sentences in half), chunks are built from WHOLE sentences:

  - a chunk grows until it reaches CHUNK_TARGET_WORDS
  - the last sentence of a chunk is repeated at the start of the next
    one (1-sentence overlap) so ideas that straddle a boundary stay
    retrievable
  - each chunk stores one sentence per line ("\\n"-separated), which lets
    the generation pipeline recover exact sentence boundaries later
"""

from typing import List

from app.config import Config
from app.nlp.sentences import split_sentences


def split_into_chunks(text: str,
                      target_words: int = Config.CHUNK_TARGET_WORDS,
                      max_words: int = Config.CHUNK_MAX_WORDS) -> List[str]:
    sentences = []
    for line in text.split("\n"):
        line = line.strip()
        if line:
            sentences.extend(split_sentences(line))

    chunks, current, current_words = [], [], 0
    for sentence in sentences:
        n_words = len(sentence.split())
        if current and (current_words + n_words > max_words or current_words >= target_words):
            chunks.append("\n".join(current))
            current = [current[-1]]                    # 1-sentence overlap
            current_words = len(current[0].split())
        current.append(sentence)
        current_words += n_words

    if current and (not chunks or len(current) > 1 or current_words >= 15):
        chunks.append("\n".join(current))
    return chunks
