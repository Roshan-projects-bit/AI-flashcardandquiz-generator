"""
generation/prompts.py
-----------------------
The EXACT prompt formats the model is fine-tuned on. Colab training
(colab_training/finetune_flan_t5.py) builds its examples with identical
templates - if you change a template here, change it there and retrain.

  QG   : generate question: answer: <answer> context: <1-3 sentences>
         -> <question>
  DIS  : generate distractors: question: <q> answer: <a> context: <ctx>
         -> <wrong 1>; <wrong 2>; <wrong 3>

When the fine-tuned model is NOT available the app falls back to the
public base model, which understands plain instructions better than the
terse training format, so a natural-language QG prompt is used instead.
"""


def qg_prompt(answer: str, context: str) -> str:
    return f"generate question: answer: {answer} context: {context}"


def qg_prompt_base_model(answer: str, context: str) -> str:
    return (f'Read the passage and write one clear question whose answer is "{answer}". '
            f"The question must be understandable without seeing the passage.\n\nPassage: {context}")


def distractor_prompt(question: str, answer: str, context: str) -> str:
    return f"generate distractors: question: {question} answer: {answer} context: {context}"


def format_distractor_target(distractors) -> str:
    return "; ".join(distractors)


def parse_distractors(text: str):
    return [d.strip() for d in text.split(";") if d.strip()]
