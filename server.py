"""Small web app: ask a polity question, get a grounded answer with sources (live Gemini free tier)."""
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from rag import build_index, retrieve, grounded_prompt, DATA
from llm import chat, LLMError

app = FastAPI(title="Vyasa UPSC RAG")
_col = None

def col():
    global _col
    if _col is None:
        _col = build_index(json.loads(DATA.read_text()))
    return _col

class Q(BaseModel):
    question: str = Field(min_length=3, max_length=500)

PAGE = """<!doctype html><title>Vyasa UPSC RAG</title><body style="font-family:sans-serif;max-width:700px;margin:2em auto">
<h2>UPSC polity Q&amp;A (RAG + live Gemini free tier)</h2>
<input id=q style="width:100%" value="Which article lets me go straight to the Supreme Court for my rights?"><br>
<button onclick="go()">Ask</button><pre id=o style="white-space:pre-wrap"></pre>
<script>async function go(){o.textContent='...';const r=await fetch('/ask',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({question:q.value})});const j=await r.json();o.textContent=r.ok?j.answer+'\\n\\nsources: '+j.sources.join(', '):JSON.stringify(j)}</script>
<p><a href="/docs">API docs</a></p></body>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/ask")
def ask(body: Q):
    hits = retrieve(col(), body.question, 3)
    try:
        ans = chat(grounded_prompt(body.question, hits), provider="gemini")
    except LLMError as e:
        raise HTTPException(502, str(e)[:200])
    return {"answer": ans, "sources": [h["id"] for h in hits]}
