import json, sys
from pathlib import Path
from rag import build_index, retrieve, grounded_prompt, DATA
from evaluate import run

def test_top_hit_for_article_32():
    col = build_index(json.loads(DATA.read_text()))
    assert retrieve(col, "go straight to the Supreme Court for my rights", 1)[0]["id"] == "art32"

def test_prompt_contains_ids_and_question():
    hits = [{"id": "x", "score": 1, "text": "foo"}]
    p = grounded_prompt("why?", hits)
    assert "[x] foo" in p and "Question: why?" in p

def test_eval_quality_floor():
    h1, h3 = run()
    assert h3 >= 0.9 and h1 >= 0.7
