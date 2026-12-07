"""Ask a UPSC question: retrieve notes (RAG), then have an LLM answer from them only.
Needs one API key env var (e.g. GEMINI_API_KEY for the free tier)."""
import json, sys
from rag import build_index, retrieve, grounded_prompt, DATA
from llm import chat

def ask(question, provider="gemini", k=3):
    col = build_index(json.loads(DATA.read_text()))
    hits = retrieve(col, question, k)
    return chat(grounded_prompt(question, hits), provider=provider), hits

if __name__ == "__main__":
    ans, hits = ask(" ".join(sys.argv[1:]))
    print(ans); print("sources:", [h["id"] for h in hits])
