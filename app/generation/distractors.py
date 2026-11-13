"""
generation/distractors.py
---------------------------
Builds wrong-but-plausible options for MCQs and the replacement phrase
for False statements.

Sources (best first):
  1. the fine-tuned Flan-T5 "generate distractors" task (only when your
     fine-tuned model is installed)
  2. other answers/terms and top phrases from the SAME document

Every candidate is filtered (not the answer, not part of the question or
source sentence, sensible length) and ranked by embedding similarity to
the correct answer - similar enough to be tempting, different enough to
be wrong - with a diversity check so options are not near-duplicates.
"""

from app.config import Config
from app.generation import prompts
from app.generation.model_loader import generate_batch, is_using_finetuned_model
from app.generation.qa_pipeline import normalize
from app.retrieval.embedder import embed_texts, cosine_matrix


def _valid(candidate, item):
    cand = candidate.strip()
    if not cand or len(cand.split()) > 12:
        return False
    nc, na = normalize(cand), normalize(item["answer_short"])
    if not nc or nc == na or nc in na or na in nc:
        return False
    if nc in normalize(item["question"]) or nc in normalize(item["sentence"]):
        return False
    la, lc = len(item["answer_short"].split()), len(cand.split())
    return lc <= 2 * la + 2 and la <= 2 * lc + 2


def model_distractors(items):
    """One batched call to the fine-tuned model. Returns {index: [strings]}."""
    if not items or not is_using_finetuned_model():
        return {}
    idx = [i for i, it in enumerate(items) if it["kind"] == "generated"]
    prompt_list = [prompts.distractor_prompt(items[i]["question"], items[i]["answer_short"], items[i]["context"])
                   for i in idx]
    outs = generate_batch(prompt_list, max_new_tokens=Config.DISTRACTOR_MAX_NEW_TOKENS, num_beams=4)
    return {i: prompts.parse_distractors(seqs[0]) for i, seqs in zip(idx, outs)}


def pick_distractors(items, all_items, extra_phrases, k=3, use_model=True):
    """
    Returns a list (same length as `items`) of lists with up to k distractors.
    """
    suggestions = model_distractors(items) if use_model else {}
    pool = []
    for it in all_items:
        pool.append(it["answer_short"])
    pool.extend(extra_phrases)
    pool = list(dict.fromkeys(p for p in pool if p.strip()))

    everything = list(dict.fromkeys(pool + [s for lst in suggestions.values() for s in lst] +
                                    [it["answer_short"] for it in items]))
    vecs = dict(zip(everything, embed_texts(everything))) if everything else {}

    results = []
    for i, it in enumerate(items):
        model_c = [c for c in suggestions.get(i, []) if _valid(c, it)]
        doc_c = [c for c in pool if _valid(c, it)]
        answer_vec = vecs[it["answer_short"]].reshape(1, -1)

        same_kind = {o["answer_short"] for o in all_items if o["kind"] == it["kind"]}
        scored = []
        for c in dict.fromkeys(model_c + doc_c):
            sim = float(cosine_matrix(answer_vec, vecs[c].reshape(1, -1))[0, 0])
            score = -abs(sim - 0.5)                     # tempting but different
            if c in model_c:
                score += 0.3
            if c in same_kind:
                score += 0.4                            # same sort of thing (term vs term)
            if c[0].isupper() != it["answer_short"][0].isupper():
                score -= 0.3
            scored.append((score, c))
        scored.sort(key=lambda x: -x[0])

        chosen = []
        for _, c in scored:
            nc = normalize(c)
            overlapping = any(nc in normalize(o) or normalize(o) in nc for o in chosen)
            if not overlapping and all(
                    float(cosine_matrix(vecs[c].reshape(1, -1), vecs[o].reshape(1, -1))[0, 0]) < 0.9
                    for o in chosen):
                chosen.append(c)
            if len(chosen) == k:
                break
        results.append(chosen)
    return results
