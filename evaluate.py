"""Step 3: run a sample of SQuAD questions through the RAG pipeline and score it.

    python evaluate.py --n 30 --k 4
"""

import argparse
import json
import os
from datetime import datetime

import pandas as pd
from tqdm import tqdm

from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, JUDGE_MODEL, LLM_MODEL, RESULTS_DIR, TOP_K
from data import load_squad
from metrics import (
    exact_match,
    hit_at_k,
    judge_correctness,
    judge_faithfulness,
    reciprocal_rank,
    token_f1,
)
from rag import RAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--n", type=int, default=30, help="number of questions to evaluate")
    parser.add_argument("--k", type=int, default=TOP_K, help="chunks to retrieve per question")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-judge", action="store_true", help="skip the slower LLM-as-judge metrics")
    args = parser.parse_args()

    ds, passages = load_squad()
    doc_id_of = {p: i for i, p in enumerate(passages)}
    sample = ds.shuffle(seed=args.seed).select(range(args.n))
    rag = RAG()

    rows = []
    for item in tqdm(sample, desc="Evaluating"):
        question, references = item["question"], item["answers"]["text"]
        gold_doc = doc_id_of[item["context"]]

        answer, chunks = rag.answer(question, args.k)
        retrieved = [c.doc_id for c in chunks]

        row = {
            "question": question,
            "references": " | ".join(dict.fromkeys(references)),
            "answer": answer,
            "gold_doc_id": gold_doc,
            "retrieved_doc_ids": retrieved,
            "hit@k": hit_at_k(retrieved, gold_doc),
            "mrr": reciprocal_rank(retrieved, gold_doc),
            "exact_match": exact_match(answer, references),
            "f1": token_f1(answer, references),
        }
        if not args.no_judge:
            context = "\n\n".join(c.text for c in chunks)
            row["faithfulness"] = judge_faithfulness(question, context, answer)
            row["correctness"] = judge_correctness(question, answer, references)
        rows.append(row)

    df = pd.DataFrame(rows)
    metric_cols = [c for c in ["hit@k", "mrr", "exact_match", "f1", "faithfulness", "correctness"] if c in df]
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "n_questions": args.n,
            "top_k": args.k,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "embed_model": EMBED_MODEL,
            "llm_model": LLM_MODEL,
            "judge_model": None if args.no_judge else JUDGE_MODEL,
        },
        "metrics": {m: round(float(df[m].mean()), 3) for m in metric_cols},
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = os.path.join(RESULTS_DIR, f"results-{stamp}.csv")
    df.to_csv(csv_path, index=False)
    with open(os.path.join(RESULTS_DIR, f"summary-{stamp}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Config ===")
    for key, value in summary["config"].items():
        print(f"  {key:15} {value}")
    print("\n=== Metrics (averaged over questions) ===")
    for key, value in summary["metrics"].items():
        print(f"  {key:15} {value:.3f}")
    print(f"\nPer-question results: {csv_path}")


if __name__ == "__main__":
    main()
