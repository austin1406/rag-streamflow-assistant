"""Per-answer latency, token and cost metrics.

Every answer (one-shot /api/query or the agent) gets a `metrics` block:
  retrieval_ms, generation_ms, total_ms, llm_calls, input_tokens, output_tokens, cost_usd
and one JSON line is appended to data/metrics.jsonl (METRICS_LOG overrides the path; set it
to "off" to disable). `python -m rag.metrics` prints p50/p95 latency, token and cost totals.

Tokens come from the provider's own usage report (Anthropic `usage`, OpenAI/Groq `usage`,
Ollama `prompt_eval_count`/`eval_count`), never from estimating. Cost needs a price:
Ollama is free; for API providers set LLM_PRICE_INPUT_PER_MTOK and LLM_PRICE_OUTPUT_PER_MTOK
(USD per million tokens, from the provider's pricing page). Without them cost_usd is null
rather than a guess.
"""
import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_LOG = Path(__file__).resolve().parent.parent / "data" / "metrics.jsonl"


def log_path():
    value = os.getenv("METRICS_LOG", "").strip()
    if value.lower() in ("off", "0", "false", "none"):
        return None
    return Path(value) if value else DEFAULT_LOG


def prices(provider: str | None):
    """(input, output) USD per million tokens, or None when unknown."""
    if provider == "ollama":
        return (0.0, 0.0)
    try:
        return (float(os.environ["LLM_PRICE_INPUT_PER_MTOK"]), float(os.environ["LLM_PRICE_OUTPUT_PER_MTOK"]))
    except (KeyError, ValueError):
        return None


def cost_usd(provider, input_tokens, output_tokens):
    p = prices(provider)
    if p is None or input_tokens is None or output_tokens is None:
        return None
    return round((input_tokens * p[0] + output_tokens * p[1]) / 1_000_000, 6)


class Meter:
    """Collects timings and token usage for one answer."""

    def __init__(self):
        self.started = time.perf_counter()
        self.retrieval_ms = 0.0
        self.generation_ms = 0.0
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_known = True

    def wrap_retrieve(self, retrieve_fn):
        def timed(*args, **kwargs):
            t = time.perf_counter()
            try:
                return retrieve_fn(*args, **kwargs)
            finally:
                self.retrieval_ms += (time.perf_counter() - t) * 1000
        return timed

    def wrap_backend(self, backend):
        return MeteredBackend(backend, self)

    def add_generation(self, ms, usage):
        self.generation_ms += ms
        self.llm_calls += 1
        if usage and usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
            self.input_tokens += usage["input_tokens"]
            self.output_tokens += usage["output_tokens"]
        else:
            self.usage_known = False

    def result(self, provider=None, model=None) -> dict:
        known = self.usage_known and self.llm_calls > 0
        input_tokens = self.input_tokens if known else None
        output_tokens = self.output_tokens if known else None
        return {
            "retrieval_ms": round(self.retrieval_ms, 1),
            "generation_ms": round(self.generation_ms, 1),
            "total_ms": round((time.perf_counter() - self.started) * 1000, 1),
            "llm_calls": self.llm_calls,
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd(provider, input_tokens, output_tokens) if self.llm_calls else None,
        }


class MeteredBackend:
    """Times generate() and reads the token usage the backend recorded on its last call."""

    def __init__(self, backend, meter: Meter):
        self._backend = backend
        self._meter = meter
        self.name = getattr(backend, "name", None)
        self.model = getattr(backend, "model", None)

    def generate(self, prompt):
        t = time.perf_counter()
        try:
            return self._backend.generate(prompt)
        finally:
            self._meter.add_generation((time.perf_counter() - t) * 1000, getattr(self._backend, "last_usage", None))


def record(endpoint: str, question: str, metrics: dict, ok: bool) -> None:
    """Appends one JSON line; logging must never break an answer, so errors are swallowed."""
    path = log_path()
    if path is None:
        return
    line = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "endpoint": endpoint,
            "ok": ok, "question_chars": len(question), **metrics}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
    except OSError:
        pass


def _pct(values, q):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 1)


def summarize(lines: list[dict]) -> dict:
    """p50/p95 latency per stage, token averages and total cost, per endpoint."""
    out = {}
    for endpoint in sorted({l["endpoint"] for l in lines}):
        rows = [l for l in lines if l["endpoint"] == endpoint]
        with_tokens = [l for l in rows if l.get("input_tokens") is not None]
        costs = [l["cost_usd"] for l in rows if l.get("cost_usd") is not None]
        out[endpoint] = {
            "answers": len(rows),
            "ok": sum(1 for l in rows if l["ok"]),
            **{f"{stage}_p50": _pct([l[f"{stage}_ms"] for l in rows], 0.5) for stage in ("retrieval", "generation", "total")},
            **{f"{stage}_p95": _pct([l[f"{stage}_ms"] for l in rows], 0.95) for stage in ("retrieval", "generation", "total")},
            "avg_input_tokens": round(statistics.mean(l["input_tokens"] for l in with_tokens)) if with_tokens else None,
            "avg_output_tokens": round(statistics.mean(l["output_tokens"] for l in with_tokens)) if with_tokens else None,
            "total_cost_usd": round(sum(costs), 6) if costs else None,
            "priced_answers": len(costs),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Summarize data/metrics.jsonl")
    parser.add_argument("path", nargs="?", default=None)
    args = parser.parse_args()
    path = Path(args.path) if args.path else (log_path() or DEFAULT_LOG)
    if not path.exists():
        raise SystemExit(f"No metrics yet at {path}; ask the app a question first.")
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for endpoint, s in summarize(lines).items():
        print(f"{endpoint}: {s['answers']} answers ({s['ok']} ok)")
        for stage in ("retrieval", "generation", "total"):
            print(f"  {stage:<10} p50 {s[f'{stage}_p50']} ms   p95 {s[f'{stage}_p95']} ms")
        print(f"  tokens     avg in {s['avg_input_tokens']}   avg out {s['avg_output_tokens']}")
        cost = s["total_cost_usd"]
        print(f"  cost       {'$' + format(cost, '.6f') if cost is not None else 'unknown (set LLM_PRICE_* env vars)'}"
              f" over {s['priced_answers']} priced answers")


if __name__ == "__main__":
    main()
