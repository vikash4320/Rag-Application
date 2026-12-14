"""Command line usage:
  python cli.py ingest data/pdfs/paper.pdf
  python cli.py ask "What is the main contribution?"
"""
import sys
from ingest import pdf_to_chunks
from store import VectorStore
from rag_pipeline import RAGPipeline

if len(sys.argv) < 3:
    sys.exit(__doc__)

store = VectorStore()
cmd, arg = sys.argv[1], " ".join(sys.argv[2:])
if cmd == "ingest":
    print(f"Indexed {store.add_chunks(pdf_to_chunks(arg))} chunks from {arg}")
elif cmd == "ask":
    res = RAGPipeline(store).ask(arg)
    print("\n" + res["answer"] + "\n\nSources:")
    for i, d in enumerate(res["sources"], 1):
        print(f" [{i}] {d['meta']['source']} p.{d['meta']['page']} (score {d['score']:.2f})")
