import os
import streamlit as st
import config
from ingest import pdf_to_chunks
from store import VectorStore
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="Advanced PDF RAG", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run downloads them)...")
def get_pipeline():
    return RAGPipeline(VectorStore())


rag = get_pipeline()
os.makedirs("data/pdfs", exist_ok=True)

with st.sidebar:
    st.title("📚 PDF RAG")
    st.caption(f"LLM: {config.LLM_PROVIDER} | Embeddings: bge-small | Reranker: MiniLM")

    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Ingest PDFs", type="primary", disabled=not files):
        for f in files:
            path = os.path.join("data/pdfs", f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            with st.spinner(f"Processing {f.name}..."):
                n = rag.store.add_chunks(pdf_to_chunks(path))
            st.success(f"{f.name}: {n} chunks indexed")
        rag.retriever.refresh()

    sources = rag.store.sources()
    st.subheader("Indexed documents")
    for s in sources:
        c1, c2 = st.columns([4, 1])
        c1.write(f"📄 {s}")
        if c2.button("🗑", key=f"del_{s}"):
            rag.store.delete_source(s)
            rag.retriever.refresh()
            st.rerun()

    st.divider()
    scope = st.selectbox("Search in", ["All documents"] + sources)
    top_k = st.slider("Final chunks (top-k)", 2, 10, config.FINAL_TOP_K)
    multi = st.toggle("Multi-query expansion", value=True)
    if st.button("Clear chat"):
        rag.reset()
        st.session_state.msgs = []
        st.rerun()

st.header("Ask your documents")
st.session_state.setdefault("msgs", [])

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for i, d in enumerate(m["sources"], 1):
                    st.markdown(f"**[{i}] {d['meta']['source']} — page {d['meta']['page']}** "
                                f"(rerank score {d['score']:.2f})")
                    st.caption(d["text"][:500] + "...")

if q := st.chat_input("Ask a question about your PDFs"):
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving and thinking..."):
                res = rag.ask(q, top_k, multi, None if scope == "All documents" else scope)
            st.markdown(res["answer"])
            with st.expander("Pipeline details"):
                st.write("**Standalone question:**", res["standalone_question"])
                st.write("**Search queries:**", res["queries"])
            with st.expander("Sources"):
                for i, d in enumerate(res["sources"], 1):
                    st.markdown(f"**[{i}] {d['meta']['source']} — page {d['meta']['page']}** "
                                f"(rerank score {d['score']:.2f})")
                    st.caption(d["text"][:500] + "...")
            st.session_state.msgs.append({"role": "assistant", "content": res["answer"],
                                          "sources": res["sources"]})
        except Exception as e:
            st.error(str(e))
