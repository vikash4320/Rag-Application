"""FastAPI backend + professional web UI.
Run:  uvicorn server:app --reload --port 8000   then open http://localhost:8000
"""
import os
import re
import uuid
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from ingest import pdf_to_chunks
from rag_pipeline import RAGPipeline
from store import VectorStore

PDF_DIR = "data/pdfs"
os.makedirs(PDF_DIR, exist_ok=True)

app = FastAPI(title="Advanced PDF RAG")
store = VectorStore()
base = RAGPipeline(store)
sessions: dict[str, RAGPipeline] = {}


def get_session(sid: str) -> RAGPipeline:
    if sid not in sessions:  # per-user chat memory, shared retriever
        sessions[sid] = RAGPipeline(store, retriever=base.retriever)
    return sessions[sid]


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None
    top_k: int = config.FINAL_TOP_K
    multi_query: bool = True
    source: str | None = None


@app.get("/api/info")
def info():
    model = config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.GEMINI_MODEL
    return {"provider": config.LLM_PROVIDER, "model": model, "chunks": store.col.count()}


@app.get("/api/docs")
def list_docs():
    data = store.col.get(include=["metadatas"])
    counts: dict[str, dict] = {}
    for m in data["metadatas"]:
        d = counts.setdefault(m["source"], {"name": m["source"], "chunks": 0, "pages": 0})
        d["chunks"] += 1
        d["pages"] = max(d["pages"], m["page"])
    return sorted(counts.values(), key=lambda d: d["name"])


@app.post("/api/upload")
def upload(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            results.append({"name": f.filename, "error": "Only PDF files are supported"})
            continue
        name = re.sub(r"[^\w.\- ]", "_", os.path.basename(f.filename))
        path = os.path.join(PDF_DIR, name)
        with open(path, "wb") as out:
            out.write(f.file.read())
        try:
            n = store.add_chunks(pdf_to_chunks(path))
            results.append({"name": name, "chunks": n})
        except Exception as e:
            results.append({"name": name, "error": str(e)})
    base.retriever.refresh()
    return results


@app.delete("/api/docs/{name}")
def delete_doc(name: str):
    store.delete_source(name)
    base.retriever.refresh()
    path = os.path.join(PDF_DIR, os.path.basename(name))
    if os.path.exists(path):
        os.remove(path)
    return {"deleted": name}


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Empty question")
    sid = req.session_id or str(uuid.uuid4())
    try:
        res = get_session(sid).ask(req.question, req.top_k, req.multi_query, req.source)
    except Exception as e:
        raise HTTPException(500, str(e))
    return {
        "session_id": sid,
        "answer": res["answer"],
        "standalone_question": res["standalone_question"],
        "queries": res["queries"],
        "sources": [{"source": d["meta"]["source"], "page": d["meta"]["page"],
                     "score": round(d["score"], 3), "text": d["text"]} for d in res["sources"]],
    }


@app.post("/api/reset/{sid}")
def reset(sid: str):
    sessions.pop(sid, None)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
