import re
import string
from collections import Counter

import ollama

from config import JUDGE_MODEL

# ---------- Retrieval metrics (need to know the correct passage) ----------


def hit_at_k(retrieved_doc_ids: list[int], gold_doc_id: int) -> float:
    return float(gold_doc_id in retrieved_doc_ids)


def reciprocal_rank(retrieved_doc_ids: list[int], gold_doc_id: int) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids, 1):
        if doc_id == gold_doc_id:
            return 1 / rank
    return 0.0


# ---------- Answer metrics vs. reference answers (standard SQuAD scoring) ----------


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, references: list[str]) -> float:
    return float(any(normalize(prediction) == normalize(r) for r in references))


def token_f1(prediction: str, references: list[str]) -> float:
    def f1(pred: str, ref: str) -> float:
        pred_tokens, ref_tokens = normalize(pred).split(), normalize(ref).split()
        common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
        if common == 0:
            return 0.0
        precision, recall = common / len(pred_tokens), common / len(ref_tokens)
        return 2 * precision * recall / (precision + recall)

    return max(f1(prediction, r) for r in references)


# ---------- LLM-as-judge metrics ----------

# Small judge models follow instructions placed *after* a long context much
# more reliably, so every prompt ends with the task.
FAITHFULNESS_PROMPT = """CONTEXT:
{context}

QUESTION: {question}
ANSWER: {answer}

You are checking a question-answering system for hallucinations.
Is the ANSWER supported by the CONTEXT above? Use only the CONTEXT, not your own knowledge.
Quote the supporting sentence from the CONTEXT (or say there is none), then on the last line write VERDICT: YES or VERDICT: NO."""

CORRECTNESS_PROMPT = """QUESTION: {question}
REFERENCE answers: {references}
PREDICTED answer: {answer}

You are grading a question-answering system.
Does the PREDICTED answer mean the same thing as any of the REFERENCE answers?
Ignore differences in wording, formatting, or extra detail.
Explain in one sentence, then on the last line write VERDICT: YES or VERDICT: NO."""

ABSTAIN = "i dont know"


def _judge(prompt: str, model: str) -> float:
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_predict": 200},
    )
    verdicts = re.findall(r"VERDICT:\s*(YES|NO)", response["message"]["content"].upper())
    return float(bool(verdicts) and verdicts[-1] == "YES")


def judge_faithfulness(question: str, context: str, answer: str, model: str = JUDGE_MODEL) -> float:
    # Declining to answer can't be a hallucination.
    if normalize(answer) == ABSTAIN:
        return 1.0
    return _judge(FAITHFULNESS_PROMPT.format(context=context, question=question, answer=answer), model)


def judge_correctness(question: str, answer: str, references: list[str], model: str = JUDGE_MODEL) -> float:
    if normalize(answer) == ABSTAIN:
        return 0.0
    refs = " | ".join(dict.fromkeys(references))
    return _judge(CORRECTNESS_PROMPT.format(question=question, references=refs, answer=answer), model)
