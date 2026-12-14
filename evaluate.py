"""Simple evaluation. Create eval_set.json:
[{"question": "...", "keywords": ["word1", "word2"], "page": 3}, ...]
Metrics: retrieval hit-rate (correct page in top-k), answer keyword recall.
Run: python evaluate.py eval_set.json
"""
import json
import sys
from store import VectorStore
from rag_pipeline import RAGPipeline

items = json.load(open(sys.argv[1]))
rag = RAGPipeline(VectorStore())
hit = kw = 0
for it in items:
    rag.reset()
    r = rag.ask(it["question"])
    pages = {d["meta"]["page"] for d in r["sources"]}
    h = it.get("page") in pages
    ans = r["answer"].lower()
    k = sum(w.lower() in ans for w in it.get("keywords", [])) / max(1, len(it.get("keywords", [])))
    hit += h
    kw += k
    print(f"{'HIT ' if h else 'MISS'} kw={k:.2f}  {it['question']}")
n = len(items)
print(f"\nRetrieval hit-rate: {hit/n:.2%} | Keyword recall: {kw/n:.2%}")
