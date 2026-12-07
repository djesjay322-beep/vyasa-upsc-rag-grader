"""Mini RAG: chunk -> embed (local, free) -> store in Chroma (vector DB) -> retrieve.
Embeddings: fastembed BAAI/bge-small-en-v1.5 (runs locally, no API key).
"""
import json, sys
from pathlib import Path
import chromadb
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
DATA = Path(__file__).parent / "polity_notes.json"
_model = None

def embedder():
    global _model
    if _model is None:
        _model = TextEmbedding(MODEL)
    return _model

def embed(texts):
    return [v.tolist() for v in embedder().embed(texts)]

def build_index(docs, path=None):
    client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
    try:
        client.delete_collection("notes")
    except Exception:
        pass
    col = client.create_collection("notes", metadata={"hnsw:space": "cosine"})
    col.add(ids=[d["id"] for d in docs], documents=[d["text"] for d in docs],
            embeddings=embed([d["text"] for d in docs]))
    return col

def retrieve(col, question, k=3):
    res = col.query(query_embeddings=embed([question]), n_results=k)
    return [{"id": i, "score": round(1 - d, 3), "text": t}
            for i, d, t in zip(res["ids"][0], res["distances"][0], res["documents"][0])]

def grounded_prompt(question, hits):
    ctx = "\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    return ("Answer using only the context. If the answer is not in the context, say you don't know. "
            "Cite the [id].\n\nContext:\n" + ctx + "\n\nQuestion: " + question)

if __name__ == "__main__":
    docs = json.loads(DATA.read_text())
    col = build_index(docs)
    q = " ".join(sys.argv[1:]) or "Which article lets me go straight to the Supreme Court for my rights?"
    hits = retrieve(col, q)
    for h in hits:
        print(h["score"], h["id"], "-", h["text"][:90])
    print("\n--- prompt for an LLM ---\n" + grounded_prompt(q, hits))
