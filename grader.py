"""Rubric grader: scores a student answer by how many key points it covers.
A key point counts as covered when some sentence of the answer is semantically close
(cosine similarity of local embeddings >= threshold). No API key, no paid model.
"""
import json, re
import numpy as np
from pathlib import Path
from rag import embed

RUBRICS = Path(__file__).parent / "pyq_rubrics.json"
THRESHOLD = 0.70

def load_rubrics():
    return {r["id"]: r for r in json.loads(RUBRICS.read_text())}

def sentences(text):
    parts = [s.strip() for s in re.split(r"[.;\n]+", text) if len(s.strip().split()) >= 3]
    return parts or [text.strip()]

def grade(answer, rubric, threshold=THRESHOLD):
    sents = sentences(answer)
    S = np.array(embed(sents)); K = np.array(embed(rubric["key_points"]))
    S /= np.linalg.norm(S, axis=1, keepdims=True); K /= np.linalg.norm(K, axis=1, keepdims=True)
    sim = K @ S.T
    results = []
    for kp, row in zip(rubric["key_points"], sim):
        best = float(row.max())
        results.append({"key_point": kp, "similarity": round(best, 2), "covered": best >= threshold})
    covered = sum(r["covered"] for r in results)
    total = len(results)
    return {"question": rubric["question"], "score": f"{covered}/{total}",
            "covered": [r["key_point"] for r in results if r["covered"]],
            "missing": [r["key_point"] for r in results if not r["covered"]],
            "detail": results}

if __name__ == "__main__":
    import sys
    rid = sys.argv[1]; ans = " ".join(sys.argv[2:])
    print(json.dumps(grade(ans, load_rubrics()[rid]), indent=2))
