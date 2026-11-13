"""
generation/verifier.py
------------------------
Round-trip quality check. A small SQuAD-trained extractive QA model
(free, ~260 MB) is asked each generated question using only its source
text. If it does not recover (roughly) the intended answer, the question
was vague, wrong, or unanswerable - so we throw it away.

This is the single biggest filter against "questions that make no sense".
"""

import re
import string
import threading
from collections import Counter

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from app.config import Config

_tok = None
_model = None
_lock = threading.Lock()
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _load():
    global _tok, _model
    if _model is None:
        print(f"[verifier] Loading {Config.VERIFIER_MODEL_NAME}")
        _tok = AutoTokenizer.from_pretrained(Config.VERIFIER_MODEL_NAME)
        _model = AutoModelForQuestionAnswering.from_pretrained(Config.VERIFIER_MODEL_NAME).to(_device)
        _model.eval()


def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, truth: str) -> float:
    pred, gold = _normalize(prediction).split(), _normalize(truth).split()
    if not pred or not gold:
        return 0.0
    common = Counter(pred) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def answer_questions(questions, contexts, batch_size=16):
    """Returns the extractive-QA model's predicted answer string per (q, ctx) pair."""
    with _lock:
        _load()
        predictions = []
        for i in range(0, len(questions), batch_size):
            qs, cs = questions[i:i + batch_size], contexts[i:i + batch_size]
            enc = _tok(qs, cs, truncation="only_second", max_length=384, padding=True,
                       return_offsets_mapping=True, return_tensors="pt")
            offsets = enc.pop("offset_mapping")
            with torch.no_grad():
                out = _model(**{k: v.to(_device) for k, v in enc.items()})
            for b in range(len(qs)):
                seq_ids = enc.sequence_ids(b)
                ctx_idx = [t for t, sid in enumerate(seq_ids) if sid == 1]
                if not ctx_idx:
                    predictions.append("")
                    continue
                start_logits = out.start_logits[b].cpu()
                end_logits = out.end_logits[b].cpu()
                best, best_span = -1e9, (ctx_idx[0], ctx_idx[0])
                for s in ctx_idx:
                    for e in ctx_idx:
                        if s <= e <= s + 30:
                            score = float(start_logits[s] + end_logits[e])
                            if score > best:
                                best, best_span = score, (s, e)
                s, e = best_span
                predictions.append(cs[b][int(offsets[b][s][0]):int(offsets[b][e][1])])
        return predictions


def score_questions(questions, contexts, expected_answers):
    """Returns (predicted_answers, f1_scores) for each generated question."""
    preds = answer_questions(questions, contexts)
    f1s = [token_f1(pred, gold) for pred, gold in zip(preds, expected_answers)]
    return preds, f1s
