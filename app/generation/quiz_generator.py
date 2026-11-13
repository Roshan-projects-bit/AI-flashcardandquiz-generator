"""
generation/quiz_generator.py
------------------------------
Quiz questions (Multiple Choice and True/False) built from the SAME
verified item pool as the flashcards.

MCQ
  - generated item : the model's question; options = correct answer +
                     3 distractors (see distractors.py)
  - definition item: "Which of the following is described as: '<definition>'?"
                     answer = the term, options = other terms from the document
  - an item only becomes an MCQ if 3 real distractors exist - no filler options

True / False
  - True  : a real sentence from the document
  - False : the SAME sentence with its key phrase (or defined term)
            swapped for a plausible wrong one, so it stays on-topic
  - sentences that need the previous sentence ("It is used to...") are skipped
"""

import random
import re

from app.generation.distractors import pick_distractors
from app.generation.qa_pipeline import build_items, is_self_contained

SUPPORTED_TYPES = ("mcq", "true_false")


def _replace_first(text, old, new):
    """Replace the first WHOLE-WORD occurrence (so 'Data' never matches inside 'Database')."""
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, text, count=1, flags=re.IGNORECASE)


def _has_acronym_tag(sentence, phrase):
    """'Transaction Processing System (TPS)' - swapping the phrase would leave a telltale '(TPS)'."""
    return re.search(re.escape(phrase) + r"\s*\([A-Za-z]{2,}\)", sentence) is not None


def _build_mcq(item, distractors):
    if item["kind"] == "definition":
        question = f"Which of the following is best described as: \u201c{item['definition']}\u201d?"
    else:
        question = item["question"]
    choices = distractors[:3] + [item["answer_short"]]
    random.shuffle(choices)
    return {"type": "mcq", "question": question, "choices": choices,
            "correct_answer": item["answer_short"]}


def _build_true_false(item, replacement, make_false):
    sentence = item["sentence"]
    if make_false and replacement and not _has_acronym_tag(sentence, item["answer_short"]):
        if item["kind"] == "definition":
            term = item["term"]
            statement = replacement[:1].upper() + replacement[1:] + sentence[len(term):] \
                if sentence.lower().startswith(term.lower()) else None
        else:
            statement = _replace_first(sentence, item["answer_short"], replacement)
        if statement and statement.strip().lower() != sentence.strip().lower():
            return {"type": "true_false", "question": statement, "choices": ["True", "False"],
                    "correct_answer": "False"}
    return {"type": "true_false", "question": sentence, "choices": ["True", "False"],
            "correct_answer": "True"}


def generate_quiz_questions(chunks, types, per_type: int = 3, topic=None):
    """
    Returns (questions, info). `questions` is a list of dicts
    {type, question, choices, correct_answer}.
    """
    types = [t for t in types if t in SUPPORTED_TYPES] or list(SUPPORTED_TYPES)
    pool_target = min(60, int(per_type * len(types) * 1.6) + 3)
    items, info = build_items(chunks, pool_target, topic=topic)
    if not items:
        return [], info
    extra = info["extra_phrases"]

    questions, used = [], set()

    if "mcq" in types:
        order = [i for i in list(range(0, len(items), 2)) + list(range(1, len(items), 2))
                 if items[i]["mcq_ok"]]
        trial = order[: per_type * 2]
        picks = pick_distractors([items[i] for i in trial], items, extra, k=3)
        made = 0
        for i, distractors in zip(trial, picks):
            if made >= per_type:
                break
            if len(distractors) == 3:
                questions.append(_build_mcq(items[i], distractors))
                used.add(i); made += 1

    if "true_false" in types:
        order = [i for i in range(len(items)) if i not in used and is_self_contained(items[i]["sentence"])]
        candidates_pool = order[: max(per_type * 3, 12)]
        reps = dict(zip(candidates_pool,
                        pick_distractors([items[i] for i in candidates_pool], items, extra, k=1, use_model=False)))

        # Try to alternate True/False, but only mark an item "False" when we
        # actually have a usable swap (a real distractor, and no giveaway
        # acronym tag) - otherwise move on to the next candidate rather than
        # silently defaulting everything to True.
        made, n_false, remaining = 0, 0, list(candidates_pool)
        while made < per_type and remaining:
            want_false = n_false <= made // 2          # keep it close to 50/50
            picked = None
            for i in remaining:
                rep = reps.get(i)
                usable_false = bool(rep) and not _has_acronym_tag(items[i]["sentence"], items[i]["answer_short"])
                if want_false == usable_false:
                    picked = i
                    break
            if picked is None:                          # nothing matches the preference - take anything left
                picked = remaining[0]
            remaining.remove(picked)

            rep = reps.get(picked)
            make_false = want_false and bool(rep) and not _has_acronym_tag(
                items[picked]["sentence"], items[picked]["answer_short"])
            questions.append(_build_true_false(items[picked], rep[0] if rep else None, make_false=make_false))
            used.add(picked)
            made += 1
            n_false += make_false

    return questions, info
