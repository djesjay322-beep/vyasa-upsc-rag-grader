# Vyasa UPSC RAG and Answer Grader (Python)

Live demo (free hosting, first request after idle takes about a minute): https://vyasa-upsc-rag-grader.onrender.com  (type a polity question, get a grounded answer with sources)

A small Python version of what my live Telegram bot Vyasa does inside n8n:
find the right study note for a UPSC question, answer from it, and grade a student's answer.
This is a separate demo with its own sample notes. It does not touch the live bot.

## What is in here
| File | What it does |
|---|---|
| `rag.py` | Embeds notes with a local model (fastembed, BAAI/bge-small-en-v1.5), stores them in ChromaDB, retrieves top-k by cosine similarity, builds a grounded prompt |
| `evaluate.py` | Retrieval eval on 15 hand-written questions (hit@1, hit@3) |
| `grader.py` | Rubric grader: a key point counts as covered when a sentence of the answer is semantically close to it. Returns score, covered and missing points as JSON |
| `llm.py` | LLM client over plain HTTP: OpenAI-compatible endpoints (OpenAI, Gemini, OpenRouter, Groq) and Anthropic. Retries on 429/5xx, JSON mode, keys from env vars |
| `server.py` | Small FastAPI app (web page plus `/ask`) that runs retrieve then a live Gemini answer. Deployed with the Dockerfile |
| `answer.py` | Retrieve, then ask an LLM to answer from the context only |
| `test_*.py` | 12 pytest tests |

## Run
```bash
pip install -r requirements.txt
python rag.py "Which article lets me go straight to the Supreme Court?"
python evaluate.py
python grader.py q1 "Article 32 lets people move the Supreme Court directly for Fundamental Rights."
python -m pytest -q
GEMINI_API_KEY=... python answer.py "When can President's Rule be imposed?"   # live Gemini call, free tier
uvicorn server:app --port 8000   # web demo, needs GEMINI_API_KEY
```

## Results (local run)
- Retrieval: hit@1 = 1.00 and hit@3 = 1.00 on 15 questions. The corpus is only 14 short notes, so this is a sanity check, not a benchmark.
- Grader: a full answer scores 3/3, a partial answer 1/3, an off-topic answer 0/3 (tests assert the ordering).
- LLM client: unit tests use a local mock server (request shape, retry on 503, JSON fence stripping, missing key). Separately, real calls to Gemini (free tier, `gemini-3.5-flash-lite`, override with `LLM_MODEL`) work. Example: for "Which article lets me go straight to the Supreme Court for my rights?" the answer was "Article 32 lets a person move the Supreme Court directly for the enforcement of Fundamental Rights [art32]", sources art32, art21, art19.

## Limits
- Sample notes are short facts written for this demo, not the NCERT text.
- The grader checks coverage of key points. It does not judge writing quality or catch wrong statements that sound close to a key point.
- Threshold 0.70 was picked by hand on four rubrics.

## How this was built
I build with AI coding assistants. I directed the design, ran and read the tests, and can explain how each part works.
I do not claim hand-written coding speed.
