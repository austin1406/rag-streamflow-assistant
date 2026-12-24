"""Scores every retrieval strategy on the same questions, on both metrics, with no LLM involved.

Usage:
    python -m eval.compare_retrieval [--top-k 5]

Writes eval/retrieval_comparison.json and prints a table. Each strategy is run on the same
index, so the differences come from retrieval alone.
"""
import argparse
import json
import time
from pathlib import Path

from eval.run_eval import grade_fact, grade_retrieval
from rag.retrieval import MODES, retrieve

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
OUT_PATH = Path(__file__).resolve().parent / "retrieval_comparison.json"


def compare(top_k: int = 5) -> list[dict]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    rows = []
    for mode in MODES:
        for dedupe in (False, True):
            source_hits = fact_hits = 0
            misses = []
            started = time.perf_counter()
            for q in questions:
                chunks = retrieve(q["question"], top_k=top_k, mode=mode, dedupe=dedupe)
                source_ok = grade_retrieval(chunks, q["expect_source_contains"])
                fact_ok = grade_fact(chunks, q["expect_answer_contains"])
                source_hits += source_ok
                fact_hits += fact_ok
                if not (source_ok and fact_ok):
                    misses.append({"question": q["question"], "source_ok": source_ok, "fact_ok": fact_ok})
            seconds = time.perf_counter() - started
            rows.append({
                "mode": mode,
                "dedupe": dedupe,
                "questions": len(questions),
                "source_hits": source_hits,
                "fact_hits": fact_hits,
                "ms_per_query": round(1000 * seconds / len(questions), 1),
                "misses": misses,
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    rows = compare(args.top_k)
    OUT_PATH.write_text(json.dumps({"top_k": args.top_k, "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"{'strategy':<22}{'right source':>14}{'fact found':>12}{'ms/query':>10}")
    for r in rows:
        name = r["mode"] + (" + dedupe" if r["dedupe"] else "")
        n = r["questions"]
        print(f"{name:<22}{r['source_hits']:>9}/{n:<4}{r['fact_hits']:>7}/{n:<4}{r['ms_per_query']:>10}")
    print(f"\nWrote {OUT_PATH.name}")


if __name__ == "__main__":
    main()
