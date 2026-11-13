"""
generation/flashcard_generator.py
-----------------------------------
Flashcards = the answer-first pipeline's items shown as Question -> Answer.

  definition item : Q "What is data?"         A <the full defining sentence>
  generated item  : Q <model question>         A <answer phrase>
                    + the source sentence is kept so the card can show
                      WHY that is the answer.
"""

from app.generation.qa_pipeline import build_items


def generate_flashcards(chunks, num_cards: int = 8, existing_questions=None, topic=None):
    """
    existing_questions : questions already saved for this document; new
                          cards that repeat them (exactly or by meaning)
                          are dropped.
    topic              : optional focus text; only the most relevant
                          chunks are used (the retrieval / RAG step).

    Returns (cards, info) where cards is a list of
    {question, answer, source_chunk_text} and info has pipeline stats.
    """
    items, info = build_items(chunks, num_cards, topic=topic, exclude_questions=existing_questions)
    cards = []
    for it in items:
        cards.append({
            "question": it["question"],
            "answer": it["answer"],
            # definition cards already answer with the full sentence
            "source_chunk_text": None if it["kind"] == "definition" else it["sentence"],
        })
    return cards, info
