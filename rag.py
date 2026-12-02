"""Step 2: the RAG pipeline itself. Run directly to ask a single question:

    python rag.py "Which NFL team won Super Bowl 50?"
"""

import argparse
from dataclasses import dataclass

import chromadb
import ollama
from sentence_transformers import SentenceTransformer

from config import COLLECTION, DB_DIR, EMBED_MODEL, LLM_MODEL, QUERY_PREFIX, TOP_K

PROMPT = """Answer the question using only the context below.
Reply with a short answer (a few words), not a full sentence.
If the context does not contain the answer, reply "I don't know".

Context:
{context}

Question: {question}
Answer:"""


@dataclass
class Chunk:
    text: str
    doc_id: int
    score: float


class RAG:
    def __init__(self, llm_model: str = LLM_MODEL):
        self.llm_model = llm_model
        self.embedder = SentenceTransformer(EMBED_MODEL)
        client = chromadb.PersistentClient(path=DB_DIR)
        try:
            self.collection = client.get_collection(COLLECTION)
        except Exception as exc:
            raise SystemExit("No vector store found. Run `python ingest.py` first.") from exc

    def retrieve(self, question: str, k: int = TOP_K) -> list[Chunk]:
        query = self.embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)
        res = self.collection.query(query_embeddings=query.tolist(), n_results=k)
        return [
            Chunk(text=doc, doc_id=meta["doc_id"], score=1 - dist)
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        context = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))
        response = ollama.chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
            options={"temperature": 0},
        )
        return response["message"]["content"].strip()

    def answer(self, question: str, k: int = TOP_K) -> tuple[str, list[Chunk]]:
        chunks = self.retrieve(question, k)
        return self.generate(question, chunks), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RAG system a question.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=TOP_K, help="number of chunks to retrieve")
    args = parser.parse_args()

    answer, chunks = RAG().answer(args.question, args.k)
    print("\nRetrieved chunks:")
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] (doc {c.doc_id}, similarity {c.score:.3f}) {c.text[:160]}...")
    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
