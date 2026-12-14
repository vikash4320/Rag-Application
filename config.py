import os
from dotenv import load_dotenv

load_dotenv()

# ---- LLM (free APIs) ----
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ---- Local free models (no API needed) ----
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---- Storage ----
DB_DIR = "data/chroma_db"
COLLECTION = "pdf_rag"

# ---- Chunking ----
CHUNK_SIZE = 900      # characters
CHUNK_OVERLAP = 150

# ---- Retrieval ----
CANDIDATES_PER_RETRIEVER = 20   # from vector search and from BM25
FINAL_TOP_K = 5                 # after reranking
RRF_K = 60
