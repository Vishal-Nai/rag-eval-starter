"""Step 1 (run once): load passages -> chunk -> embed -> store in Chroma."""

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION, DB_DIR, EMBED_MODEL
from data import load_squad

ADD_BATCH = 2000


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def main() -> None:
    _, passages = load_squad()

    ids, docs, metas = [], [], []
    for doc_id, passage in enumerate(passages):
        for i, chunk in enumerate(chunk_words(passage, CHUNK_SIZE, CHUNK_OVERLAP)):
            ids.append(f"{doc_id}-{i}")
            docs.append(chunk)
            metas.append({"doc_id": doc_id})
    print(f"{len(passages)} passages -> {len(docs)} chunks "
          f"(chunk size {CHUNK_SIZE} words, overlap {CHUNK_OVERLAP})")

    print(f"Embedding with {EMBED_MODEL} ...")
    embedder = SentenceTransformer(EMBED_MODEL)
    embeddings = embedder.encode(
        docs, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    )

    client = chromadb.PersistentClient(path=DB_DIR)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    for start in range(0, len(docs), ADD_BATCH):
        end = start + ADD_BATCH
        collection.add(
            ids=ids[start:end],
            documents=docs[start:end],
            metadatas=metas[start:end],
            embeddings=embeddings[start:end].tolist(),
        )
    print(f"Stored {collection.count()} chunks in ./{DB_DIR}")


if __name__ == "__main__":
    main()
