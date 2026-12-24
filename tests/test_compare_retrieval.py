"""The CI retrieval gate and report, on hand-made rows (no index or model needed)."""
from eval.compare_retrieval import markdown_report, regressions

DEFAULT = ("hybrid", True)


def row(mode, dedupe, fact, source=None, misses=()):
    return {"mode": mode, "dedupe": dedupe, "questions": 50, "source_hits": source or fact,
            "fact_hits": fact, "ms_per_query": 37.0,
            "misses": [{"question": q, "source_ok": True, "fact_ok": False} for q in misses]}


def test_no_regression_when_scores_hold():
    base = [row("dense", False, 40), row("hybrid", True, 48)]
    assert regressions(base, base, DEFAULT, tolerance=1) == []


def test_losing_one_fact_is_within_tolerance_two_is_not():
    base = [row("dense", False, 40), row("hybrid", True, 48)]
    assert regressions([row("dense", False, 40), row("hybrid", True, 47)], base, DEFAULT, 1) == []
    problems = regressions([row("dense", False, 40), row("hybrid", True, 46)], base, DEFAULT, 1)
    assert len(problems) == 1 and "48 to 46" in problems[0]


def test_default_below_vector_only_fails_even_without_a_baseline():
    problems = regressions([row("dense", False, 45), row("hybrid", True, 44)], [], DEFAULT, 1)
    assert len(problems) == 1 and "below vector-only" in problems[0]


def test_markdown_marks_default_shows_deltas_and_lists_misses():
    base = [row("dense", False, 40), row("hybrid", True, 47)]
    rows = [row("dense", False, 40), row("hybrid", True, 48, misses=["Touchet R2?"])]
    md = markdown_report(rows, base, DEFAULT)
    assert "**hybrid + dedupe (default)**" in md
    assert "48/50 (+1)" in md and "40/50 |" in md
    assert "- Touchet R2?" in md
