import os

DATASET = "rajpurkar/squad"
SPLIT = "validation"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# bge models retrieve better when queries (not passages) carry this instruction.
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
# Small judges are lenient (qwen2.5:1.5b marked clearly wrong answers as correct),
# so grade with a stronger model than the one generating answers.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5:7b")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "120"))  # words
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))  # words
TOP_K = int(os.getenv("TOP_K", "4"))

DB_DIR = os.getenv("DB_DIR", "chroma_db")
COLLECTION = "squad"
RESULTS_DIR = "results"
