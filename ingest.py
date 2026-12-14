"""PDF loading + chunking with page-level metadata."""
import hashlib
import os
import fitz  # PyMuPDF
import config


def load_pdf(path: str) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] (1-indexed)."""
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((i, text))
    return pages


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph-aware chunking with character overlap."""
    paras = [p.strip() for p in text.replace("\r", "").split("\n\n") if p.strip()]
    # Break very long paragraphs by sentence-ish boundaries
    units = []
    for p in paras:
        if len(p) <= size:
            units.append(p)
        else:
            buf = ""
            for s in p.replace("\n", " ").split(". "):
                if len(buf) + len(s) + 2 > size and buf:
                    units.append(buf.strip())
                    buf = ""
                buf += s + ". "
            if buf.strip():
                units.append(buf.strip())

    chunks, cur = [], ""
    for u in units:
        if len(cur) + len(u) + 1 <= size:
            cur = f"{cur}\n{u}".strip()
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap:] if overlap and cur else ""
            cur = f"{tail}\n{u}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def pdf_to_chunks(path: str) -> list[dict]:
    source = os.path.basename(path)
    out = []
    for page_no, text in load_pdf(path):
        for idx, ch in enumerate(chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            uid = hashlib.md5(f"{source}-{page_no}-{idx}-{ch[:50]}".encode()).hexdigest()
            out.append({"id": uid, "text": ch,
                        "meta": {"source": source, "page": page_no, "chunk": idx}})
    return out
