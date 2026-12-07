"""Retrieval eval: hit@1 and hit@3 on hand-written questions."""
import json
from rag import build_index, retrieve, DATA
CASES = [
 ("Which article lets a person approach the Supreme Court directly for fundamental rights?","art32"),
 ("When can the President take over a state government?","art356"),
 ("Who added the words socialist and secular to the Preamble and when?","preamble"),
 ("What did Kesavananda Bharati decide about amendments?","art368"),
 ("How many fundamental duties are there?","fd"),
 ("Can the Rajya Sabha reject a money bill?","money"),
 ("Which body conducts elections to Parliament?","ec"),
 ("Who audits the accounts of the Union and states?","cag"),
 ("Which amendment brought in GST?","gst"),
 ("Is the right to privacy part of the right to life?","art21"),
 ("What freedoms do citizens get under the Constitution?","art19"),
 ("How many members can the Rajya Sabha have?","rs"),
 ("What are the Directive Principles and are courts able to enforce them?","dpsp"),
 ("Equal protection of laws for everyone","art14"),
 ("What is the maximum size of the Lok Sabha?","ls"),
]
def run():
    col = build_index(json.loads(DATA.read_text()))
    h1 = h3 = 0
    for q, gold in CASES:
        ids = [h["id"] for h in retrieve(col, q, 3)]
        h1 += ids[0] == gold; h3 += gold in ids
        if ids[0] != gold: print("MISS@1", q, "->", ids, "gold", gold)
    n = len(CASES)
    return h1 / n, h3 / n
if __name__ == "__main__":
    a, b = run()
    print(f"hit@1 = {a:.2f}   hit@3 = {b:.2f}   ({len(CASES)} questions)")
