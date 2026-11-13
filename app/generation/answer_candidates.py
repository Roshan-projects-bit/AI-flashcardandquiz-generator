"""
generation/answer_candidates.py
---------------------------------
"Answer-first" step 1: decide WHAT to ask about before asking anything.

For each sentence we enumerate short noun-phrase-like n-grams (1-4 words),
drop junk (starting/ending with stop-words, crossing punctuation, weak
single words) and give each a heuristic score (capitalised terms,
acronyms, numbers, phrase length). The pipeline then re-ranks them by
embedding similarity to their chunk (KeyBERT-style: phrases that are
central to the passage beat incidental ones).

Because the answer is chosen from the text, it is always correct - the
model only has to write a question for it.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_STOP = set(ENGLISH_STOP_WORDS) | {
    "also", "using", "use", "used", "uses", "etc", "may", "can", "various", "many",
    "one", "two", "like", "make", "makes", "help", "helps", "get", "gets", "new",
    "example", "examples", "important", "different", "several", "including",
}
# sklearn's list contains real content words that matter in study material
# ("system", "computer", "part"...). Keep them out of the stop-word set.
_STOP -= {"system", "computer", "interest", "fire", "detail", "bill", "front", "back", "top",
          "bottom", "side", "part", "amount", "name", "show", "find", "give", "call", "move",
          "serve", "describe", "fill", "full", "empty", "thick", "thin", "cry", "mill", "found"}
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-'/&]*")
_BAD_CHARS = re.compile(r"[,;:()\[\]\"]")
_LENGTH_BONUS = {1: 0.0, 2: 0.5, 3: 0.6, 4: 0.4}


def sentence_candidates(sentence: str, max_ngram: int = 4, keep: int = 8):
    """Returns up to `keep` dicts {answer, score} for one sentence, best first."""
    tokens = [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(sentence)]
    found = {}
    for i in range(len(tokens)):
        for n in range(1, max_ngram + 1):
            j = i + n - 1
            if j >= len(tokens):
                break
            words = [t[0] for t in tokens[i:j + 1]]
            if words[0].lower() in _STOP or words[-1].lower() in _STOP:
                continue
            phrase = sentence[tokens[i][1]:tokens[j][2]]
            if _BAD_CHARS.search(phrase):
                continue

            caps = sum(1 for k, w in enumerate(words) if w[0].isupper() and i + k != 0)
            acronym = any(w.isupper() and len(w) >= 2 for w in words)
            number = any(ch.isdigit() for w in words for ch in w)
            if n == 1 and not (caps or acronym or number) and len(words[0]) < 7:
                continue                                  # weak single word
            if all(w.lower() in _STOP for w in words):
                continue

            score = 0.8 * min(caps, 2) + (1.0 if acronym else 0.0) + (0.5 if number else 0.0)
            score += _LENGTH_BONUS.get(n, 0.0)
            if n >= 2 and all(w[0].isupper() for w in words):
                score += 0.5                              # complete capitalised term, e.g. "Decision Support System"
            key = phrase.lower()
            if key not in found or score > found[key]["score"]:
                found[key] = {"answer": phrase, "score": score}

    cands = list(found.values())
    # Drop fragments of a longer, almost-as-good phrase ("Processing System"
    # inside "Transaction Processing System"): answers should be complete terms.
    cands = [c for c in cands
             if not any(o is not c and len(o["answer"]) > len(c["answer"])
                        and c["answer"].lower() in o["answer"].lower()
                        and o["score"] >= c["score"] - 0.3 for o in cands)]
    cands.sort(key=lambda c: c["score"], reverse=True)
    return cands[:keep]
