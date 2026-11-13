# %% [markdown]
# # Fine-tune Flan-T5-base for the AI Flashcard & Quiz Generator
#
# **Runtime > Change runtime type > GPU (T4 is fine).** Then run every cell top to bottom.
#
# Two tasks are trained together in ONE model (multi-task):
#
# | task | input | target |
# |---|---|---|
# | **Answer-aware question generation** | `generate question: answer: <answer> context: <1-3 sentences>` | the question |
# | **Distractor generation** (for MCQs) | `generate distractors: question: <q> answer: <a> context: <ctx>` | `wrong1; wrong2; wrong3` |
#
# Data (all free): **SQuAD v1.1** + **SciQ** (question generation), **SciQ** + **RACE** (distractors),
# plus your OWN examples if you add `custom_qg.jsonl` / `custom_distractors.jsonl` (strongly recommended).
#
# Choose a profile in the next cell. Rough T4 times (verify with the progress bar):
# quick 15-25 min, standard 1-2 h, full 3-5 h (use a bigger GPU or Colab Pro for `full`).
# Checkpoints go to Google Drive (if you allow it) so a disconnect does not lose progress -
# just re-run all cells and training resumes.

# %%
import inspect
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter

PROFILE = os.environ.get("PROFILE", "standard")          # "quick" | "standard" | "full"
USE_GOOGLE_DRIVE = True                                    # save checkpoints + final model to Drive

PROFILES = {
    #            SQuAD QG   SciQ QG   SciQ dist.  RACE dist.  epochs
    "quick":    dict(qg_squad=6000,  qg_sciq=1500, dis_sciq=3000,  dis_race=1000, epochs=1),
    "standard": dict(qg_squad=24000, qg_sciq=6000, dis_sciq=9000,  dis_race=3000, epochs=2),
    "full":     dict(qg_squad=45000, qg_sciq=9000, dis_sciq=11000, dis_race=6000, epochs=3),
}

MODEL_NAME = "google/flan-t5-base"
VERIFIER_NAME = "distilbert-base-cased-distilled-squad"    # used only for evaluation
MAX_SOURCE_LEN, MAX_TARGET_LEN = 320, 48
LEARNING_RATE = 2e-4
EFFECTIVE_BATCH = 32
SEED = 42
CUSTOM_REPEAT = 3            # your hand-written examples are repeated this many times
N_EVAL_QG, N_EVAL_DIS = 400, 300


def install_requirements():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44,<5",
                           "datasets>=2.20", "accelerate>=0.33", "sentencepiece", "rouge_score", "sacrebleu"])


# %%
# ---------------------------------------------------------------------------
# Prompt templates. MUST stay identical to app/generation/prompts.py
# (tests/test_smoke.py::test_8 checks this).
# ---------------------------------------------------------------------------
def qg_prompt(answer, context):
    return f"generate question: answer: {answer} context: {context}"


def qg_prompt_base_model(answer, context):
    return (f'Read the passage and write one clear question whose answer is "{answer}". '
            f"The question must be understandable without seeing the passage.\n\nPassage: {context}")


def distractor_prompt(question, answer, context):
    return f"generate distractors: question: {question} answer: {answer} context: {context}"


def distractor_prompt_base_model(question, answer, context):
    return ("Write three plausible but incorrect answer options for this question, separated by semicolons.\n\n"
            f"Question: {question}\nCorrect answer: {answer}\nPassage: {context}")


def format_distractor_target(distractors):
    return "; ".join(distractors)


# ---------------------------------------------------------------------------
# Sentence splitter. Identical copy of app/nlp/sentences.py so training
# contexts look exactly like the contexts built at inference time.
# ---------------------------------------------------------------------------
_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "fig", "eq", "dr", "mr", "mrs", "ms", "prof",
    "no", "approx", "inc", "ltd", "co", "st", "al", "cf", "viz", "sec", "vol",
}
_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=["\'(\[]?[A-Z0-9])')


def split_sentence_spans(text):
    spans = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        end = match.start()
        chunk = text[start:end]
        last_word = chunk.split()[-1].lower().rstrip(".") if chunk.split() else ""
        if last_word in _ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
            continue
        spans.append((start, end))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


# %%
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def norm(text):
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def words(text):
    return len(text.split())


def clean_ws(text):
    return re.sub(r"\s+", " ", text).strip()


def context_window(text, answer_start, rng):
    """
    1-3 sentence window around the sentence containing `answer_start`.
    Random window shape during training (this sentence only / +previous /
    +next / both) so the model copes with chunk edges at inference time,
    where the app always supplies previous + current + next sentence.
    """
    spans = split_sentence_spans(text)
    idx = next((i for i, (s, e) in enumerate(spans) if s <= answer_start < e), None)
    if idx is None:
        return None
    mode = rng.choices(["one", "prev", "next", "both"], weights=[0.2, 0.15, 0.2, 0.45])[0]
    lo = max(0, idx - (1 if mode in ("prev", "both") else 0))
    hi = min(len(spans) - 1, idx + (1 if mode in ("next", "both") else 0))
    return " ".join(text[s:e].strip() for s, e in spans[lo:hi + 1])


_STOP = set("the a an of to in and or is are was were be for on with as by at from that this it its what which who how why when where".split())


def best_window(article, query, rng_unused=None):
    """Sentence(s) of a long article that overlap most with the question+answer."""
    sents = [article[s:e].strip() for s, e in split_sentence_spans(article)]
    if not sents:
        return None
    q = {w for w in re.findall(r"\w+", query.lower()) if w not in _STOP}
    scores = [len(q & set(re.findall(r"\w+", s.lower()))) for s in sents]
    i = max(range(len(sents)), key=lambda k: scores[k])
    return " ".join(sents[max(0, i - 1): i + 2])


def _shuffled(rows, seed):
    if hasattr(rows, "shuffle"):                       # Hugging Face dataset
        return rows.shuffle(seed=seed)
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows


def load_first(specs, split):
    """Try several dataset ids (Hugging Face renamed some) and return the first that loads."""
    from datasets import load_dataset
    last_error = None
    for spec in specs:
        name, config = (spec, None) if isinstance(spec, str) else spec
        try:
            return load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        except Exception as error:                      # noqa: BLE001
            last_error = error
    raise RuntimeError(f"Could not load any of {specs}: {last_error}")


# %%
# ---------------------------------------------------------------------------
# Training-example builders. Each returns a list of {"input", "target", "task"}.
# `rows` may be a Hugging Face dataset or a plain list of dicts (for tests).
# ---------------------------------------------------------------------------
def _valid_question(question, answer):
    return 4 <= words(question) <= 30 and norm(answer) not in norm(question)


def build_qg_from_squad(rows, n, seed=SEED):
    rng = random.Random(seed)
    out = []
    for row in _shuffled(rows, seed):
        if len(out) >= n:
            break
        if not row["answers"]["text"]:
            continue
        context, question = clean_ws(row["context"]), clean_ws(row["question"])
        answer, start = clean_ws(row["answers"]["text"][0]), row["answers"]["answer_start"][0]
        if words(answer) > 12:
            continue
        # SQuAD offsets refer to the raw context; re-locate after whitespace cleaning
        if context != row["context"]:
            start = context.lower().find(answer.lower())
            if start < 0:
                continue
        window = context_window(context, start, rng)
        if not window or answer.lower() not in window.lower() or not _valid_question(question, answer):
            continue
        out.append({"input": qg_prompt(answer, window), "target": question, "task": "qg"})
    return out


def build_qg_from_sciq(rows, n, seed=SEED):
    rng = random.Random(seed)
    out = []
    for row in _shuffled(rows, seed):
        if len(out) >= n:
            break
        support, answer, question = clean_ws(row["support"]), clean_ws(row["correct_answer"]), clean_ws(row["question"])
        if not support or "_" in question:
            continue
        start = support.lower().find(answer.lower())
        if start < 0 or words(answer) > 12:
            continue
        window = context_window(support, start, rng)
        if window and answer.lower() in window.lower() and _valid_question(question, answer):
            out.append({"input": qg_prompt(answer, window), "target": question, "task": "qg"})
    return out


def _distractors_ok(answer, distractors):
    ds = [clean_ws(d) for d in distractors]
    return (len(ds) == 3 and all(ds) and len({norm(d) for d in ds}) == 3
            and all(words(d) <= 12 and norm(d) != norm(answer) for d in ds))


def build_dis_from_sciq(rows, n, seed=SEED):
    rng = random.Random(seed)
    out = []
    for row in _shuffled(rows, seed):
        if len(out) >= n:
            break
        support, answer, question = clean_ws(row["support"]), clean_ws(row["correct_answer"]), clean_ws(row["question"])
        ds = [row["distractor1"], row["distractor2"], row["distractor3"]]
        if not support or "_" in question or not _distractors_ok(answer, ds):
            continue
        start = support.lower().find(answer.lower())
        context = context_window(support, start, rng) if start >= 0 else best_window(support, question + " " + answer)
        if not context:
            continue
        ds = [clean_ws(d) for d in ds]
        rng.shuffle(ds)
        out.append({"input": distractor_prompt(question, answer, context),
                    "target": format_distractor_target(ds), "task": "dis"})
    return out


def build_dis_from_race(rows, n, seed=SEED):
    rng = random.Random(seed)
    out = []
    for row in _shuffled(rows, seed):
        if len(out) >= n:
            break
        question, options = clean_ws(row["question"]), [clean_ws(o) for o in row["options"]]
        if "_" in question or len(options) != 4 or any(words(o) > 10 for o in options):
            continue
        idx = ord(row["answer"]) - ord("A")
        answer = options[idx]
        ds = [o for i, o in enumerate(options) if i != idx]
        if not _distractors_ok(answer, ds):
            continue
        context = best_window(clean_ws(row["article"]), question + " " + answer)
        if not context:
            continue
        rng.shuffle(ds)
        out.append({"input": distractor_prompt(question, answer, context),
                    "target": format_distractor_target(ds), "task": "dis"})
    return out


def load_custom(path_qg="custom_qg.jsonl", path_dis="custom_distractors.jsonl"):
    """
    Your own examples (highly recommended - 100-300 lines from YOUR subject's
    lecture notes noticeably improves results). One JSON object per line:
      custom_qg.jsonl          {"context": "...", "answer": "...", "question": "..."}
      custom_distractors.jsonl {"context": "...", "question": "...", "answer": "...",
                                "distractors": ["wrong1", "wrong2", "wrong3"]}
    """
    out = []
    for path, kind in ((path_qg, "qg"), (path_dis, "dis")):
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if kind == "qg":
                ex = {"input": qg_prompt(r["answer"], r["context"]), "target": r["question"], "task": "qg"}
            else:
                ex = {"input": distractor_prompt(r["question"], r["answer"], r["context"]),
                      "target": format_distractor_target(r["distractors"]), "task": "dis"}
            out.extend([ex] * CUSTOM_REPEAT)
    return out


# %%
# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def build_datasets(profile):
    p = PROFILES[profile]
    squad = load_first(["rajpurkar/squad", "squad"], "train")
    sciq = load_first(["allenai/sciq", "sciq"], "train")
    train = build_qg_from_squad(squad, p["qg_squad"]) + build_qg_from_sciq(sciq, p["qg_sciq"])
    train += build_dis_from_sciq(sciq, p["dis_sciq"])
    try:
        race = load_first([("ehovy/race", "all"), ("race", "all")], "train")
        train += build_dis_from_race(race, p["dis_race"])
    except Exception as error:                          # noqa: BLE001
        print("WARNING: RACE could not be loaded, continuing without it:", error)
    train += load_custom()
    random.Random(SEED).shuffle(train)

    squad_val = load_first(["rajpurkar/squad", "squad"], "validation")
    sciq_test = load_first(["allenai/sciq", "sciq"], "test")
    eval_qg = build_qg_from_squad(squad_val, N_EVAL_QG, seed=1)
    eval_dis = build_dis_from_sciq(sciq_test, N_EVAL_DIS, seed=1)
    print(f"train examples: {len(train)}  ({Counter(e['task'] for e in train)})")
    print(f"held-out eval : {len(eval_qg)} QG (SQuAD val), {len(eval_dis)} distractor (SciQ test)")
    return train, eval_qg, eval_dis


def tokenize_examples(examples, tokenizer):
    from datasets import Dataset
    ds = Dataset.from_list([{"input": e["input"], "target": e["target"]} for e in examples])

    def encode(batch):
        model_inputs = tokenizer(batch["input"], max_length=MAX_SOURCE_LEN, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=MAX_TARGET_LEN, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return ds.map(encode, batched=True, remove_columns=ds.column_names)


def train_model(train_examples, profile, work_dir, final_dir):
    import torch
    from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, T5ForConditionalGeneration, T5Tokenizer)
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then re-run.")
    ampere = torch.cuda.get_device_capability(0)[0] >= 8
    # T5-family models overflow in fp16 (NaN / garbage loss). Use bf16 on Ampere+ GPUs, fp32 on a T4.
    per_device = 16 if ampere else 8
    accumulation = max(1, EFFECTIVE_BATCH // per_device)
    print(f"GPU: {torch.cuda.get_device_name(0)} | precision: {'bf16' if ampere else 'fp32'} | "
          f"batch {per_device} x {accumulation}")

    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    tokenized = tokenize_examples(train_examples, tokenizer).train_test_split(test_size=min(1000, len(train_examples) // 10), seed=SEED)

    epochs = PROFILES[profile]["epochs"]
    steps_per_epoch = max(1, len(tokenized["train"]) // (per_device * accumulation))
    eval_steps = max(100, steps_per_epoch // 2)

    arg_names = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    args = dict(
        output_dir=os.path.join(work_dir, "checkpoints"),
        per_device_train_batch_size=per_device, per_device_eval_batch_size=per_device,
        gradient_accumulation_steps=accumulation,
        learning_rate=LEARNING_RATE, weight_decay=0.01, warmup_ratio=0.05, lr_scheduler_type="linear",
        num_train_epochs=epochs, bf16=ampere, fp16=False,
        save_strategy="steps", save_steps=eval_steps, eval_steps=eval_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=50, report_to="none", seed=SEED, dataloader_num_workers=2,
        predict_with_generate=False,
    )
    args["eval_strategy" if "eval_strategy" in arg_names else "evaluation_strategy"] = "steps"

    trainer_kwargs = dict(
        model=model, args=Seq2SeqTrainingArguments(**args),
        train_dataset=tokenized["train"], eval_dataset=tokenized["test"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
    )
    trainer_kwargs["processing_class" if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters
                    else "tokenizer"] = tokenizer
    trainer = Seq2SeqTrainer(**trainer_kwargs)

    last = get_last_checkpoint(args["output_dir"]) if os.path.isdir(args["output_dir"]) else None
    print("Resuming from", last) if last else print("Starting a fresh run")
    trainer.train(resume_from_checkpoint=last)

    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(os.path.join(final_dir, "training_summary.json"), "w") as f:
        json.dump({"profile": profile, "profile_settings": PROFILES[profile], "n_train": len(train_examples),
                   "learning_rate": LEARNING_RATE, "effective_batch": per_device * accumulation,
                   "precision": "bf16" if ampere else "fp32", "log_history": trainer.state.log_history}, f, indent=1)
    return model, tokenizer


# %%
# ---------------------------------------------------------------------------
# Evaluation: fine-tuned vs the untouched base model (numbers for your report)
# ---------------------------------------------------------------------------
def token_f1(pred, gold):
    p, g = norm(re.sub(r"\b(a|an|the)\b", " ", pred.lower())).split(), norm(re.sub(r"\b(a|an|the)\b", " ", gold.lower())).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def generate_texts(model, tokenizer, prompts, max_new_tokens, batch_size=32, num_beams=4):
    import torch
    model.eval()
    device = next(model.parameters()).device
    outputs = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                        max_length=MAX_SOURCE_LEN).to(device)
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=num_beams,
                                 no_repeat_ngram_size=3, early_stopping=True)
        outputs += tokenizer.batch_decode(ids, skip_special_tokens=True)
    return [o.strip() for o in outputs]


def _parse_qg_input(prompt):
    answer = prompt.split("answer:", 1)[1].split(" context:", 1)[0].strip()
    context = prompt.split(" context:", 1)[1].strip()
    return answer, context


def evaluate_qg(model, tokenizer, eval_qg, use_base_prompt, qa_pipe):
    from rouge_score import rouge_scorer
    import sacrebleu
    prompts_, refs, answers, contexts = [], [], [], []
    for ex in eval_qg:
        answer, context = _parse_qg_input(ex["input"])
        answers.append(answer); contexts.append(context); refs.append(ex["target"])
        prompts_.append(qg_prompt_base_model(answer, context) if use_base_prompt else ex["input"])
    hyps = generate_texts(model, tokenizer, prompts_, 40)

    scorer = rouge_scorer.RougeScorer(["rougeL"])
    rouge_l = sum(scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)) / len(hyps)
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    preds = qa_pipe([{"question": h, "context": c} for h, c in zip(hyps, contexts)], batch_size=16)
    answerable = sum(token_f1(p["answer"], a) >= 0.5 for p, a in zip(preds, answers)) / len(hyps)
    bigrams = [tuple(b) for h in hyps for b in zip(h.lower().split(), h.lower().split()[1:])]
    metrics = {
        "rougeL": round(rouge_l, 4), "bleu": round(bleu, 2),
        "answerable_by_QA_model": round(answerable, 4),       # round-trip check, higher = better questions
        "distinct_bigrams": round(len(set(bigrams)) / max(1, len(bigrams)), 4),
        "duplicate_question_rate": round(1 - len(set(map(norm, hyps))) / len(hyps), 4),
        "avg_question_words": round(sum(words(h) for h in hyps) / len(hyps), 2),
        "ends_with_question_mark": round(sum(h.endswith("?") for h in hyps) / len(hyps), 4),
    }
    return metrics, hyps


def evaluate_distractors(model, tokenizer, eval_dis, use_base_prompt):
    prompts_, golds, answers = [], [], []
    for ex in eval_dis:
        q = ex["input"].split("question:", 1)[1].split(" answer:", 1)[0].strip()
        a = ex["input"].split(" answer:", 1)[1].split(" context:", 1)[0].strip()
        c = ex["input"].split(" context:", 1)[1].strip()
        answers.append(a); golds.append([norm(d) for d in ex["target"].split(";")])
        prompts_.append(distractor_prompt_base_model(q, a, c) if use_base_prompt else ex["input"])
    hyps = generate_texts(model, tokenizer, prompts_, 48)
    valid = overlap = 0
    for h, a, g in zip(hyps, answers, golds):
        ds = [x.strip() for x in h.split(";") if x.strip()]
        if len(ds) == 3 and len({norm(d) for d in ds}) == 3 and all(norm(d) != norm(a) for d in ds):
            valid += 1
        overlap += sum(norm(d) in g for d in ds) / max(1, len(ds))
    return {"valid_format_rate": round(valid / len(hyps), 4),
            "gold_distractor_overlap": round(overlap / len(hyps), 4)}, hyps


def run_evaluation(tuned_model, tokenizer, eval_qg, eval_dis, out_dir):
    import csv
    import torch
    from transformers import T5ForConditionalGeneration, pipeline
    device = 0 if torch.cuda.is_available() else -1
    qa_pipe = pipeline("question-answering", model=VERIFIER_NAME, device=device)

    print("Evaluating the untouched base model (zero-shot)...")
    base = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(next(tuned_model.parameters()).device)
    base_qg, base_hyps = evaluate_qg(base, tokenizer, eval_qg, True, qa_pipe)
    base_dis, _ = evaluate_distractors(base, tokenizer, eval_dis, True)
    del base

    print("Evaluating the fine-tuned model...")
    tuned_qg, tuned_hyps = evaluate_qg(tuned_model, tokenizer, eval_qg, False, qa_pipe)
    tuned_dis, tuned_dis_hyps = evaluate_distractors(tuned_model, tokenizer, eval_dis, False)

    report = {"question_generation": {"base_flan_t5": base_qg, "fine_tuned": tuned_qg},
              "distractors": {"base_flan_t5": base_dis, "fine_tuned": tuned_dis}}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(report, open(os.path.join(out_dir, "evaluation_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))

    # 40 samples to rate by hand (1-5) - human evaluation is a strong addition to a project report
    with open(os.path.join(out_dir, "samples_for_human_rating.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["context", "answer", "base_question", "finetuned_question",
                    "rating_base_1to5", "rating_finetuned_1to5"])
        for ex, b, t in list(zip(eval_qg, base_hyps, tuned_hyps))[:40]:
            answer, context = _parse_qg_input(ex["input"])
            w.writerow([context, answer, b, t, "", ""])
    print("\nSample distractors from the fine-tuned model:")
    for ex, h in list(zip(eval_dis, tuned_dis_hyps))[:5]:
        print(" Q:", ex["input"].split("question:", 1)[1].split(" answer:", 1)[0].strip(), "->", h)
    return report


# %%
# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def main():
    install_requirements()
    work_dir = "/content/flashcard_ai"
    if USE_GOOGLE_DRIVE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            work_dir = "/content/drive/MyDrive/flashcard_ai"
        except Exception as error:                      # noqa: BLE001
            print("Drive not mounted, using local disk:", error)
    os.makedirs(work_dir, exist_ok=True)
    final_dir = os.path.join(work_dir, "flan_t5_qg_finetuned")

    train, eval_qg, eval_dis = build_datasets(PROFILE)
    model, tokenizer = train_model(train, PROFILE, work_dir, final_dir)
    run_evaluation(model, tokenizer, eval_qg, eval_dis, work_dir)

    print("\nDONE. Download the folder  flan_t5_qg_finetuned  from Google Drive (MyDrive/flashcard_ai)")
    print("and put it in your Flask project at  ml_models/flan_t5_qg_finetuned/")
    try:
        import shutil
        from google.colab import files
        shutil.make_archive("/content/flan_t5_qg_finetuned", "zip", final_dir)
        files.download("/content/flan_t5_qg_finetuned.zip")
    except Exception:                                   # noqa: BLE001
        pass


if __name__ == "__main__" or "google.colab" in sys.modules:
    if os.environ.get("SKIP_MAIN") != "1":
        main()
