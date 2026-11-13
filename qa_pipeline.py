"""
generation/qa_pipeline.py
---------------------------
The answer-first RAG pipeline that produces study items for BOTH
flashcards and quizzes.

  1. RETRIEVE   optional focus topic -> top-K relevant chunks (else the
                whole document, in order)
  2. SENTENCES  every chunk -> exact sentences; duplicates dropped
  3. DEFINE     rule-based "X is/refers to ..." definition items
  4. CANDIDATES for the remaining sentences pick answer phrases
                (heuristics + embedding centrality), spread across chunks
  5. GENERATE   fine-tuned Flan-T5 writes a question for each answer,
                using the sentence +/- neighbours as context (batched)
  6. VERIFY     a SQuAD QA model re-answers each question from the
                context; questions it cannot answer are discarded
  7. DEDUPE     near-duplicate questions removed (embeddings), also
                against questions already saved for the document

Every item is a dict:
  kind, question, answer, answer_short, sentence, context, chunk_idx,
  sent_idx, term, definition, mcq_ok
"""

import math
import re

import numpy as np

from app.config import Config
from app.generation import prompts
from app.generation.answer_candidates import sentence_candidates
from app.generation.definitions import find_definition
from app.generation.model_loader import generate_batch, is_using_finetuned_model
from app.generation.verifier import score_questions
from app.nlp.sentences import chunk_sentences
from app.retrieval.embedder import embed_texts, cosine_matrix
from app.retrieval.retriever import retrieve_relevant_chunks, retrieve_all_chunks_in_order


def normalize(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


_PRONOUN_START = ("it ", "they ", "this ", "these ", "those ", "he ", "she ", "such ", "however",
                  "therefore", "thus", "also ", "moreover", "its ", "their ")

# Equation / formula / pseudocode operators. Matched together with a digit
# (see _looks_mathematical) so ordinary sentences that merely contain a
# number ("MIS was introduced in 1971.") are never affected - only actual
# numeric equations and assignments like "radius = 1 inside" or
# "square = 2 x 2 = 4" are flagged.
_MATH_OP = re.compile(r"[=×÷\^]")
_NUM_OP_NUM = re.compile(r"\d+\s*[xX×\+\-\*/]\s*\d+")


def _looks_mathematical(sentence: str) -> bool:
    """
    True for formula/equation/assignment-style text ('radius = 1 inside',
    'square = 2 x 2 = 4', '2 + 0.4 2') that reads as nonsense when lifted
    out as a flashcard or quiz answer. Pure concept/method names with no
    digits ('Monte Carlo Method', 'Gaussian Distribution') are NOT
    flagged - this only catches sentences with an actual numeric
    equation or assignment in them.
    """
    if not any(ch.isdigit() for ch in sentence):
        return False
    return bool(_MATH_OP.search(sentence)) or bool(_NUM_OP_NUM.search(sentence))


def is_self_contained(sentence: str) -> bool:
    """False for sentences that only make sense with the previous one ('It is used to...')."""
    return not sentence.lower().startswith(_PRONOUN_START) and len(sentence.split()) >= 6


def _clean_question(question: str, answer: str, context: str):
    q = question.strip().strip('"').strip()
    q = re.sub(r"^(question|q)\s*:\s*", "", q, flags=re.IGNORECASE)
    if not q:
        return None
    if not q.endswith("?"):
        if q.split()[0].lower() in {"what", "which", "who", "whom", "whose", "when", "where", "why",
                                     "how", "is", "are", "does", "do", "can", "define", "name"}:
            q = q.rstrip(".") + "?"
        else:
            return None
    q = q[0].upper() + q[1:]
    n_words = len(q.split())
    if n_words < 4 or n_words > 30:
        return None
    if normalize(answer) and normalize(answer) in normalize(q):
        return None                                    # answer leaked into the question
    if normalize(q) == normalize(context):
        return None
    return q


def _select_chunks(chunks, topic):
    if topic and topic.strip():
        picked = retrieve_relevant_chunks(topic.strip(), chunks, top_k=Config.TOP_K_CHUNKS)
        return sorted(picked, key=lambda c: c.chunk_index)
    return retrieve_all_chunks_in_order(chunks)


def _spread(items, n):
    """Pick n items spread evenly across the list (keeps document coverage)."""
    if n >= len(items):
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def build_items(chunks, target_count: int, topic=None, exclude_questions=None):
    """
    Returns (items, info):
      items : list of item dicts, in document order, at most target_count
      info  : {"stats": {...}, "extra_phrases": [...]}  (extra_phrases are
              good unused answer-like phrases, reused as MCQ distractors)
    """
    exclude_questions = list(exclude_questions or [])
    selected = _select_chunks(chunks, topic)

    # ---- 2. sentences (global de-dup so overlapping chunks don't repeat) ----
    chunk_sents, seen, units = [], set(), []
    for ci, chunk in enumerate(selected):
        sents = chunk_sentences(chunk.text)
        chunk_sents.append(sents)
        for si, sent in enumerate(sents):
            key = normalize(sent)
            # questions/headings in the notes are context only, never "facts";
            # formulas/equations/assignments make nonsensical flashcard and
            # quiz answers, so they're excluded before anything downstream
            # (definitions, answer candidates, distractor pools) can see them
            if (len(sent.split()) < 5 or key in seen or sent.rstrip().endswith(("?", ":"))
                    or _looks_mathematical(sent)):
                continue
            seen.add(key)
            units.append({"chunk_idx": ci, "sent_idx": si, "sentence": sent})

    # ---- 3. definition items ----
    definitions, used_units = [], set()
    for u in units:
        d = find_definition(u["sentence"])
        if d:
            used_units.add((u["chunk_idx"], u["sent_idx"]))
            definitions.append({
                "kind": "definition", "question": d["question"], "answer": u["sentence"],
                "answer_short": d["short_term"], "sentence": u["sentence"],
                "context": u["sentence"], "chunk_idx": u["chunk_idx"], "sent_idx": u["sent_idx"],
                "term": d["term"], "definition": d["definition"], "mcq_ok": d["mcq_ok"],
            })
    seen_terms, unique_defs = set(), []
    for d in definitions:
        key = normalize(d["term"])
        if key not in seen_terms:
            seen_terms.add(key)
            unique_defs.append(d)
    definitions = unique_defs

    n_def = min(len(definitions), math.ceil(target_count * Config.DEFINITION_SHARE))
    chosen_defs = _spread(definitions, n_def)
    n_gen_wanted = max(target_count - len(chosen_defs), 0)

    # ---- 4. answer candidates ----
    cand_units = [u for u in units if (u["chunk_idx"], u["sent_idx"]) not in used_units]
    raw = []                                          # (unit, phrase, heuristic)
    for u in cand_units:
        for c in sentence_candidates(u["sentence"], keep=5):
            raw.append((u, c["answer"], c["score"]))

    candidates, extra_phrases = [], []
    if raw:
        chunk_vecs = embed_texts([" ".join(s) for s in chunk_sents])
        phrase_vecs = embed_texts([r[1] for r in raw])
        chunk_ids = [r[0]["chunk_idx"] for r in raw]
        sims = np.array([cosine_matrix(phrase_vecs[i:i + 1], chunk_vecs[chunk_ids[i]:chunk_ids[i] + 1])[0, 0]
                         for i in range(len(raw))])
        scored = [(r[2] + 2.0 * float(sims[i]), r[0], r[1]) for i, r in enumerate(raw)]

        best_per_sentence = {}
        for score, u, phrase in scored:
            key = (u["chunk_idx"], u["sent_idx"])
            if key not in best_per_sentence or score > best_per_sentence[key][0]:
                best_per_sentence[key] = (score, u, phrase)
        extra_phrases = [p for _, _, p in sorted(scored, key=lambda x: -x[0])[:120]]

        per_chunk = {}
        for score, u, phrase in best_per_sentence.values():
            per_chunk.setdefault(u["chunk_idx"], []).append((score, u, phrase))
        for lst in per_chunk.values():
            lst.sort(key=lambda x: -x[0])

        limit = min(Config.MAX_CANDIDATES, math.ceil(n_gen_wanted * Config.CANDIDATE_OVERSAMPLE))

        # Pick WHICH chunks to draw from first, spread evenly across the
        # whole document (start to end) - otherwise, on any document with
        # more chunks than `limit`, round-robin-from-chunk-0-upward hits the
        # limit during its very first pass and every later chunk is silently
        # never visited, so flashcards cluster around the start of the file.
        all_chunk_ids = sorted(per_chunk)
        chunk_order = _spread(all_chunk_ids, limit) if len(all_chunk_ids) > limit else all_chunk_ids

        used_phrases, rank = set(), 0
        while len(candidates) < limit and any(rank < len(per_chunk[ci]) for ci in chunk_order):
            for ci in chunk_order:                    # round-robin across the SPREAD chunk subset
                if rank < len(per_chunk[ci]) and len(candidates) < limit:
                    score, u, phrase = per_chunk[ci][rank]
                    if normalize(phrase) not in used_phrases:
                        used_phrases.add(normalize(phrase))
                        candidates.append((u, phrase))
            rank += 1

    # ---- 5+6. generate questions, verify them ----
    generated = []
    stats = {"definitions": len(chosen_defs), "candidates": len(candidates), "verified": 0}
    if candidates and n_gen_wanted:
        make_prompt = prompts.qg_prompt if is_using_finetuned_model() else prompts.qg_prompt_base_model
        contexts, prompt_list = [], []
        for u, phrase in candidates:
            sents = chunk_sents[u["chunk_idx"]]
            si = u["sent_idx"]
            ctx = " ".join(sents[max(0, si - 1): si + 2])
            contexts.append(ctx)
            prompt_list.append(make_prompt(phrase, ctx))

        outputs = generate_batch(prompt_list, max_new_tokens=Config.QG_MAX_NEW_TOKENS,
                                 num_beams=Config.GENERATION_NUM_BEAMS,
                                 num_return_sequences=Config.QG_RETURN_SEQUENCES)

        flat_q, flat_ctx, flat_ans, owner = [], [], [], []
        for idx, seqs in enumerate(outputs):
            seen_q = set()
            for seq in seqs:
                q = _clean_question(seq, candidates[idx][1], contexts[idx])
                if q and normalize(q) not in seen_q:
                    seen_q.add(normalize(q))
                    flat_q.append(q); flat_ctx.append(contexts[idx])
                    flat_ans.append(candidates[idx][1]); owner.append(idx)

        best = {}
        if flat_q:
            _, f1s = score_questions(flat_q, flat_ctx, flat_ans)
            for q, f1, idx in zip(flat_q, f1s, owner):
                if idx not in best or f1 > best[idx][0]:
                    best[idx] = (f1, q)

        def _make(idx, f1q):
            u, phrase = candidates[idx]
            return {"kind": "generated", "question": f1q[1], "answer": phrase, "answer_short": phrase,
                    "sentence": u["sentence"], "context": contexts[idx], "chunk_idx": u["chunk_idx"],
                    "sent_idx": u["sent_idx"], "term": None, "definition": None, "mcq_ok": True,
                    "_f1": f1q[0]}

        # Only questions the verifier actually confirms are used. Earlier this
        # topped up any shortfall with weak, barely-passing matches (F1 as
        # low as VERIFY_FALLBACK_F1) - that's where "random"/odd questions
        # were coming from. A shortfall is now filled with reliable
        # rule-based definitions instead (see the "top up with leftover
        # definitions" step below), never with a shaky model guess.
        strict = [_make(i, v) for i, v in sorted(best.items()) if v[0] >= Config.VERIFY_MIN_F1]
        stats["verified"] = len(strict)
        generated = sorted(strict, key=lambda it: -it["_f1"])[:n_gen_wanted]

    # ---- 7. dedupe (definitions have priority) ----
    ordered = chosen_defs + generated
    remaining_defs = [d for d in definitions if d not in chosen_defs]
    all_items = ordered
    if all_items:
        vecs = embed_texts([it["question"] for it in all_items])
        ex_vecs = embed_texts(exclude_questions) if exclude_questions else None
        ex_norm = {normalize(q) for q in exclude_questions}
        kept, kept_idx = [], []
        for i, it in enumerate(all_items):
            if normalize(it["question"]) in ex_norm:
                continue
            if ex_vecs is not None and cosine_matrix(vecs[i:i + 1], ex_vecs).max() >= Config.QUESTION_SIMILARITY_THRESHOLD:
                continue
            if it["kind"] == "generated" and kept_idx:
                if cosine_matrix(vecs[i:i + 1], vecs[kept_idx]).max() >= Config.QUESTION_SIMILARITY_THRESHOLD:
                    continue
            if any(normalize(it["question"]) == normalize(k["question"]) for k in kept):
                continue
            kept.append(it); kept_idx.append(i)
        all_items = kept

    # top up with leftover definitions if verification rejected too much
    if len(all_items) < target_count:
        have = {normalize(it["question"]) for it in all_items} | {normalize(q) for q in exclude_questions}
        for d in remaining_defs:
            if len(all_items) >= target_count:
                break
            if normalize(d["question"]) not in have:
                all_items.append(d)

    all_items = sorted(all_items, key=lambda it: (it["chunk_idx"], it["sent_idx"]))[:target_count]
    stats["final"] = len(all_items)
    return all_items, {"stats": stats, "extra_phrases": extra_phrases}
