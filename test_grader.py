import sys
from pathlib import Path
from grader import grade, load_rubrics
R = load_rubrics()

GOOD = ("Article 32 lets a citizen go directly to the Supreme Court to enforce Fundamental Rights. "
        "It is itself a Fundamental Right, the right to constitutional remedies. "
        "Dr Ambedkar called it the heart and soul of the Constitution.")
PARTIAL = "Article 32 allows people to move the Supreme Court directly when their Fundamental Rights are violated."
WRONG = "The Rajya Sabha has 250 members and one third retire every two years."

def test_full_answer_scores_all():
    assert grade(GOOD, R["q1"])["score"] == "3/3"

def test_partial_answer_scores_less_and_lists_missing():
    g = grade(PARTIAL, R["q1"])
    n = int(g["score"].split("/")[0])
    assert 1 <= n < 3 and g["missing"]

def test_off_topic_answer_scores_zero():
    assert grade(WRONG, R["q1"])["score"] == "0/3"

def test_ordering_good_over_partial_over_wrong():
    s = lambda a: int(grade(a, R["q1"])["score"][0])
    assert s(GOOD) > s(PARTIAL) > s(WRONG)
