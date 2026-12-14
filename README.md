# Advanced PDF RAG (100% free)

Chat with your PDFs using a production-style Retrieval-Augmented Generation pipeline.

## Architecture
```
PDF -> PyMuPDF -> paragraph-aware chunks (+page metadata)
    -> BGE embeddings (local, free) -> ChromaDB      \
    -> BM25 keyword index                             /  Hybrid search
Question -> history-aware rewrite -> multi-query (LLM)
         -> vector + BM25 per query -> RRF fusion
         -> cross-encoder reranker (local, free)
         -> top-k context -> LLM (Groq or Gemini free API)
         -> answer with [n] citations (file + page)
```

## Advanced features
- Hybrid search (semantic + keyword) with Reciprocal Rank Fusion
- Cross-encoder reranking for precision
- Conversational memory + follow-up question rewriting
- Multi-query expansion
- Page-level citations, per-document scoping, delete documents
- Retrieval/answer evaluation script

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # add a free GROQ_API_KEY or GEMINI_API_KEY
streamlit run app.py
```
First run downloads two small models (~150 MB total). Embeddings and reranking run locally, so only the LLM uses an API.

Free keys: Groq https://console.groq.com/keys , Gemini https://aistudio.google.com/apikey

## Professional web UI (recommended)
```bash
uvicorn server:app --port 8000
# open http://localhost:8000
```
Features: drag-and-drop PDF upload, per-user chat sessions, clickable [n] citations that highlight the source passage, pipeline transparency panel, per-document search scope, dark/light theme, responsive/mobile layout.

API endpoints: `GET /api/docs`, `POST /api/upload`, `DELETE /api/docs/{name}`, `POST /api/chat`, `POST /api/reset/{session_id}`, `GET /api/info`. Interactive docs at `/docs`.

(`streamlit run app.py` is still available as a simpler alternative UI.)

## CLI
```bash
python cli.py ingest data/pdfs/yourfile.pdf
python cli.py ask "Summarize the key findings"
```

## Tuning (config.py)
| Setting | Effect |
|---|---|
| CHUNK_SIZE / CHUNK_OVERLAP | Bigger = more context, smaller = more precise |
| CANDIDATES_PER_RETRIEVER | Recall before reranking |
| FINAL_TOP_K | Chunks sent to the LLM |

## Notes
- Scanned (image-only) PDFs need OCR first (e.g. `ocrmypdf`).
- Model names for Groq/Gemini change over time; edit them in `.env` if one is retired.
- Free tiers have rate limits; disable multi-query in the sidebar to save calls.

## Ideas to extend
HyDE, parent-document retrieval, table extraction, streaming answers, FastAPI backend, RAGAS evaluation.
