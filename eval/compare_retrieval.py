"""Scores every retrieval strategy on the same questions, on both metrics, with no LLM involved.

Usage:
    python -m eval.compare_retrieval [--top-k 5] [--markdown FILE] [--check]

--check compares against the committed eval/retrieval_comparison.json (read before it is
overwritten) and fails if the default strategy loses facts or falls below vector-only.

Writes eval/retrieval_comparison.json and prints a table. Each strategy is run on the same
index, so the differences come from retrieval alone.
"""
import argparse
import json
import os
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


def _name(row) -> str:
    return row["mode"] + (" + dedupe" if row["dedupe"] else "")


def _key(row):
    return (row["mode"], row["dedupe"])


def markdown_report(rows, baseline_rows, default_key) -> str:
    """A GitHub-flavoured table of every strategy, with the change against the committed baseline."""
    base = {_key(r): r for r in baseline_rows}

    def delta(row, field):
        if _key(row) not in base:
            return ""
        d = row[field] - base[_key(row)][field]
        return f" ({d:+d})" if d else ""

    n = rows[0]["questions"]
    lines = [
        f"### Retrieval eval: {n} questions, top-5, no LLM",
        "",
        "| Strategy | Right source | Fact found | ms / query |",
        "|---|---|---|---|",
    ]
    for r in rows:
        label = f"**{_name(r)} (default)**" if _key(r) == default_key else _name(r)
        lines.append(f"| {label} | {r['source_hits']}/{n}{delta(r, 'source_hits')} "
                     f"| {r['fact_hits']}/{n}{delta(r, 'fact_hits')} | {r['ms_per_query']} |")
    default = next(r for r in rows if _key(r) == default_key)
    misses = [m["question"] for m in default["misses"] if not m["fact_ok"]]
    if misses:
        lines += ["", f"Default strategy, fact not retrieved ({len(misses)}):"] + [f"- {q}" for q in misses]
    lines += ["", "Changes in brackets are against the committed `eval/retrieval_comparison.json`."]
    return "\n".join(lines) + "\n"


def regressions(rows, baseline_rows, default_key, tolerance: int) -> list[str]:
    """Problems that should fail CI: the default strategy losing more than `tolerance` facts
    against the baseline, or scoring below vector-only search."""
    current = {_key(r): r for r in rows}
    base = {_key(r): r for r in baseline_rows}
    problems = []
    default = current[default_key]
    if default_key in base and default["fact_hits"] < base[default_key]["fact_hits"] - tolerance:
        problems.append(f"default strategy fact found fell from {base[default_key]['fact_hits']} "
                        f"to {default['fact_hits']} (tolerance {tolerance})")
    dense = current.get(("dense", False))
    if dense and default["fact_hits"] < dense["fact_hits"]:
        problems.append(f"default strategy ({default['fact_hits']}) scores below vector-only ({dense['fact_hits']})")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--markdown", help="also append a markdown report to this file (e.g. $GITHUB_STEP_SUMMARY)")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if the default strategy regresses against the committed baseline")
    parser.add_argument("--tolerance", type=int, default=1, help="facts the default may lose before --check fails")
    args = parser.parse_args()

    default_key = (os.getenv("RETRIEVAL_MODE", "hybrid"), os.getenv("RETRIEVAL_DEDUPE", "1") in ("1", "true", "yes"))

    baseline_rows = json.loads(OUT_PATH.read_text(encoding="utf-8"))["results"] if OUT_PATH.exists() else []
    rows = compare(args.top_k)
    OUT_PATH.write_text(json.dumps({"top_k": args.top_k, "results": rows}, indent=2) + "\n", encoding="utf-8")

    print(f"{'strategy':<22}{'right source':>14}{'fact found':>12}{'ms/query':>10}")
    for r in rows:
        n = r["questions"]
        print(f"{_name(r):<22}{r['source_hits']:>9}/{n:<4}{r['fact_hits']:>7}/{n:<4}{r['ms_per_query']:>10}")
    print(f"\nWrote {OUT_PATH.name}")

    if args.markdown:
        with open(args.markdown, "a", encoding="utf-8") as f:
            f.write(markdown_report(rows, baseline_rows, default_key))

    if args.check:
        problems = regressions(rows, baseline_rows, default_key, args.tolerance)
        for p in problems:
            print(f"REGRESSION: {p}")
        if problems:
            raise SystemExit(1)
        print("No retrieval regression against the committed baseline.")


if __name__ == "__main__":
    main()
