"""Retrieval: load documents -> split by heading -> embed -> FAISS search."""
import re
from dataclasses import dataclass

import numpy as np

import config


@dataclass
class Chunk:
    source: str     # file name, e.g. 03_attendance.md
    title: str      # document title, e.g. Attendance Policy
    section: str    # section heading, e.g. Minimum attendance
    text: str       # section body


def load_chunks():
    """One chunk per '## ' section of every Markdown file."""
    chunks = []
    for path in sorted(config.KB_DIR.glob("*.md")):
        if path.name.startswith("00_"):          # skip the disclaimer file
            continue
        raw = path.read_text(encoding="utf-8")
        title = re.search(r"^# (.+)$", raw, re.M).group(1).strip()
        for part in re.split(r"^## ", raw, flags=re.M)[1:]:
            heading, _, body = part.partition("\n")
            body = " ".join(body.replace("**", "").split())
            if body:
                chunks.append(Chunk(path.name, title, heading.strip(), body))
    return chunks


class Retriever:
    def __init__(self):
        import faiss                                          # heavy imports kept local
        from sentence_transformers import SentenceTransformer
        self.chunks = load_chunks()
        self.embedder = SentenceTransformer(config.EMBED_NAME, device="cpu")
        texts = [f"{c.title} - {c.section}: {c.text}" for c in self.chunks]
        vecs = self.embedder.encode(texts, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vecs.shape[1])     # cosine similarity
        self.index.add(np.asarray(vecs, dtype="float32"))

    def search(self, question, k=config.TOP_K):
        q = self.embedder.encode([question], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [{"chunk": self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]


def format_context(chunks):
    return "\n".join(f"[{i}] ({c.title} - {c.section}) {c.text}" for i, c in enumerate(chunks, 1))


def rag_prompt(question, chunks):
    """The exact prompt used by Model 2, Model 3 AND the LoRA training data."""
    return f"{config.RAG_INSTRUCTION}\n\nContext:\n{format_context(chunks)}\n\nQuestion: {question}"
