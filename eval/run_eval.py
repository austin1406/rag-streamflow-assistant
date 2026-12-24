"""Evaluates the RAG pipeline against a fixed set of known-answer questions.

Reports two numbers:
  - retrieval hit rate: did the expected source document show up in the top-k chunks?
  - fact found: do the top-k chunks contain the expected fact, from any document?
    (fairer when the slides restate a fact from the report: a correct slide is not a miss)
  - answer accuracy: does the generated answer contain the expected fact(s)?
    (only computed if a generation backend is reachable; retrieval can be graded standalone)

Usage:
    python -m eval.run_eval [--top-k 5] [--agent] [--resume] [--limit N]

--agent grades the tool-using agent (rag/agent.py) instead of one-shot RAG. Both modes record
per-question latency and provider-reported tokens and print p50/p95 at the end.

Free API tiers cap requests per day, and the agent makes several calls per question. When the
provider says the quota is used up (HTTP 429 after retries), the run stops and saves what it has;
those questions stay ungraded rather than counted wrong. --resume keeps every graded question from
the last results file and runs only the rest, so the same command can finish the set over days.
--limit N runs at most N new questions.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()
# Model answers contain symbols like "μ" and "≈"; Windows consoles and redirected output default
# to a legacy code page that cannot encode them and would crash the run partway through.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("METRICS_LOG", "off")  # the eval prints its own summary; keep the app log clean

from rag.rag import retrieve, build_prompt
from rag.llm_backend import get_backend, BackendError
from rag import metrics

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


def grade_retrieval(chunks, expect_source_contains):
    if not expect_source_contains:
        return True
    return any(expect_source_contains.lower() in c["source"].lower() for c in chunks)


def grade_fact(chunks, expect_answer_contains):
    """True when every expected term appears somewhere in the retrieved chunks' text."""
    text = " ".join(c["text"] for c in chunks).lower()
    return all(term.lower() in text for term in expect_answer_contains)


def grade_answer(answer_text, expect_answer_contains):
    if answer_text is None:
        return None
    lower = answer_text.lower()
    return all(term.lower() in lower for term in expect_answer_contains)


def is_quota_error(message):
    """True when a backend error means the provider's rate limit or quota is exhausted."""
    return message is not None and "error 429" in str(message).lower()


def results_path(agent):
    return Path(__file__).resolve().parent / ("results_agent.json" if agent else "results.json")


def load_prior(path):
    """Graded results from an earlier run, keyed by question text. Ungraded entries are dropped."""
    if not path.exists():
        return {}
    prior = json.loads(path.read_text(encoding="utf-8"))
    return {r["question"]: r for r in prior if r.get("answer_ok") is not None}


def run(top_k=5, agent=False, resume=False, limit=None):
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    out_path = results_path(agent)
    prior = load_prior(out_path) if resume else {}
    if prior:
        print(f"Resuming: {len(prior)} question(s) already graded in {out_path.name}.\n")

    try:
        backend = get_backend()
        backend_name = backend.name
    except BackendError as e:
        backend = None
        backend_name = None
        print(f"No generation backend reachable ({e}); grading retrieval only.\n")

    results = []
    ran, stopped = 0, None
    for q in questions:
        if q["question"] in prior:
            results.append(prior[q["question"]])
            continue
        if stopped or (limit is not None and ran >= limit):
            continue
        ran += 1
        meter = metrics.Meter()
        chunks = meter.wrap_retrieve(retrieve)(q["question"], top_k=top_k)
        retrieval_ok = grade_retrieval(chunks, q["expect_source_contains"])
        fact_ok = grade_fact(chunks, q["expect_answer_contains"])

        answer_text, answer_ok, m, extra = None, None, None, {}
        if backend is not None and agent:
            from rag.agent import run_agent
            res = run_agent(q["question"], backend=backend)
            if is_quota_error(res["error"]):
                stopped = res["error"]
                continue
            m = res["metrics"]
            answer_text = res["answer"] if res["error"] is None else f"[agent failed: {res['error']}]"
            answer_ok = grade_answer(res["answer"], q["expect_answer_contains"]) if res["answer"] else False
            extra = {"tool_calls": len(res["tool_calls"]), "auto_search": any(t["auto"] for t in res["tool_calls"]),
                     "warnings": res["warnings"]}
        elif backend is not None:
            prompt = build_prompt(q["question"], chunks)
            try:
                answer_text = meter.wrap_backend(backend).generate(prompt)
                answer_ok = grade_answer(answer_text, q["expect_answer_contains"])
            except BackendError as e:
                if is_quota_error(e):
                    stopped = str(e)
                    continue
                answer_text = f"[generation failed: {e}]"
                answer_ok = False
            m = meter.result(backend.name, getattr(backend, "model", None))

        results.append({
            "question": q["question"],
            "retrieval_ok": retrieval_ok,
            "fact_ok": fact_ok,
            "answer_ok": answer_ok,
            "top_sources": [f"{c['source']} {c['loc']}" for c in chunks],
            "answer": answer_text,
            "metrics": m,
            **extra,
        })
        print(f"  {questions.index(q) + 1}/{len(questions)} answer:{'PASS' if answer_ok else ('FAIL' if answer_ok is False else '-')}", flush=True)

    if stopped:
        print(f"\nStopped: the provider's rate limit or quota is used up ({stopped[:160]})")
    remaining = len(questions) - len(results)
    if remaining:
        print(f"{remaining} question(s) not graded yet; rerun with --resume to finish.\n")
    if not results:
        return
    n = len(results)
    retrieval_hits = sum(r["retrieval_ok"] for r in results)
    print(f"Backend: {backend_name or 'none (retrieval-only run)'}")
    fact_hits = sum(r["fact_ok"] for r in results)
    print(f"Retrieval hit rate: {retrieval_hits}/{n} ({100 * retrieval_hits / n:.1f}%)")
    print(f"Fact found in top-{top_k}: {fact_hits}/{n} ({100 * fact_hits / n:.1f}%)\n")

    if backend is not None:
        graded = [r for r in results if r["answer_ok"] is not None]
        answer_hits = sum(r["answer_ok"] for r in graded)
        if graded:
            print(f"Answer accuracy: {answer_hits}/{len(graded)} ({100 * answer_hits / len(graded):.1f}%)"
                  f"{'' if len(graded) == len(questions) else f' (partial: {len(graded)} of {len(questions)})'}\n")

    for r in results:
        mark_r = "PASS" if r["retrieval_ok"] else "FAIL"
        mark_a = "PASS" if r["answer_ok"] else ("FAIL" if r["answer_ok"] is False else "-")
        print(f"[retrieval:{mark_r}] [answer:{mark_a}] {r['question']}")
        print(f"    top sources: {r['top_sources']}")
        if r["answer"]:
            print(f"    answer: {r['answer'][:200]}")
        print()

    measured = [r["metrics"] for r in results if r.get("metrics")]
    if measured:
        lines = [{"endpoint": "agent" if agent else "query", "ok": True, **mm} for mm in measured]
        s = metrics.summarize(lines)["agent" if agent else "query"]
        print(f"Latency p50/p95: total {s['total_p50']}/{s['total_p95']} ms, "
              f"generation {s['generation_p50']}/{s['generation_p95']} ms, retrieval {s['retrieval_p50']}/{s['retrieval_p95']} ms")
        print(f"Tokens per answer: avg in {s['avg_input_tokens']}, avg out {s['avg_output_tokens']}; "
              f"total cost {'$' + format(s['total_cost_usd'], '.4f') if s['total_cost_usd'] is not None else 'unknown (no prices set)'}")

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Full results written to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--agent", action="store_true", help="grade the tool-using agent instead of one-shot RAG")
    parser.add_argument("--resume", action="store_true",
                        help="keep questions already graded in the last results file; run only the rest")
    parser.add_argument("--limit", type=int, default=None, help="run at most this many new questions")
    args = parser.parse_args()
    run(top_k=args.top_k, agent=args.agent, resume=args.resume, limit=args.limit)
