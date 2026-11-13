"""
generation/model_loader.py
----------------------------
Loads Flan-T5 once (singleton) and exposes batched generation.

Model resolution: your fine-tuned model in ml_models/flan_t5_qg_finetuned/
if present, otherwise public google/flan-t5-base. Both are free.
Batching several prompts per forward pass is what keeps CPU generation
tolerable - one prompt at a time is several times slower.
"""

import os
import threading

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

from app.config import Config

_tokenizer = None
_model = None
_lock = threading.Lock()
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_model_path() -> str:
    if os.path.isdir(Config.FINE_TUNED_MODEL_DIR) and os.listdir(Config.FINE_TUNED_MODEL_DIR):
        return Config.FINE_TUNED_MODEL_DIR
    return Config.BASE_MODEL_NAME


def is_using_finetuned_model() -> bool:
    return _resolve_model_path() == Config.FINE_TUNED_MODEL_DIR


def _load():
    global _tokenizer, _model
    if _model is not None:
        return
    path = _resolve_model_path()
    print(f"[model_loader] Loading Flan-T5 from: {path} (device={_device})")
    _tokenizer = T5Tokenizer.from_pretrained(path)
    _model = T5ForConditionalGeneration.from_pretrained(path).to(_device)
    _model.eval()


def generate_batch(prompts, max_new_tokens=40, num_beams=None, num_return_sequences=1):
    """
    prompts : list[str]
    returns : list[list[str]] - for each prompt, `num_return_sequences`
              decoded outputs (best first).
    """
    if not prompts:
        return []
    num_beams = num_beams or Config.GENERATION_NUM_BEAMS
    num_return_sequences = min(num_return_sequences, num_beams)

    with _lock:                       # one generation at a time; avoids CPU thrash
        _load()
        results = []
        for i in range(0, len(prompts), Config.GENERATION_BATCH_SIZE):
            batch = prompts[i:i + Config.GENERATION_BATCH_SIZE]
            inputs = _tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                max_length=Config.MAX_INPUT_TOKENS).to(_device)
            with torch.no_grad():
                out = _model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    num_return_sequences=num_return_sequences,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            decoded = _tokenizer.batch_decode(out, skip_special_tokens=True)
            for j in range(len(batch)):
                seqs = decoded[j * num_return_sequences:(j + 1) * num_return_sequences]
                results.append([s.strip() for s in seqs])
        return results
