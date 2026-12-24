"""Latency, token and cost metrics: the Meter, the backends' usage parsing, and the log."""
import json

import pytest

from rag import llm_backend, metrics
from rag.agent import run_agent


class UsageBackend:
    name = "groq"
    model = "test-model"

    def __init__(self, replies, usage=(100, 20)):
        self.replies = list(replies)
        self.usage = usage

    def generate(self, prompt):
        self.last_usage = {"input_tokens": self.usage[0], "output_tokens": self.usage[1]}
        return self.replies.pop(0)


def fake_retrieve(question, top_k=5):
    return [{"id": "c1", "text": "R2 was 0.954", "source": "Final_Report.pdf", "loc": "page 4", "distance": 0.1}]


AGENT_REPLIES = [
    '{"tool": "search_documents", "args": {"query": "bunchgrass r2"}}',
    '{"final": {"answer": "R2 was 0.954 [1].", "citations": [1]}}',
]


def test_agent_metrics_sum_tokens_over_llm_calls_and_log_one_line(isolated_metrics_log):
    res = run_agent("R2 at Bunchgrass?", backend=UsageBackend(AGENT_REPLIES), retrieve_fn=fake_retrieve)
    m = res["metrics"]
    assert res["error"] is None
    assert m["llm_calls"] == 2
    assert (m["input_tokens"], m["output_tokens"]) == (200, 40)
    assert m["provider"] == "groq" and m["model"] == "test-model"
    assert m["total_ms"] >= m["generation_ms"] >= 0 and m["retrieval_ms"] >= 0
    lines = isolated_metrics_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["endpoint"] == "agent"


def test_cost_is_null_without_prices_and_computed_with_them(monkeypatch):
    monkeypatch.delenv("LLM_PRICE_INPUT_PER_MTOK", raising=False)
    monkeypatch.delenv("LLM_PRICE_OUTPUT_PER_MTOK", raising=False)
    assert metrics.cost_usd("groq", 1000, 100) is None
    assert metrics.cost_usd("ollama", 1000, 100) == 0.0
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_MTOK", "0.50")
    monkeypatch.setenv("LLM_PRICE_OUTPUT_PER_MTOK", "2.00")
    assert metrics.cost_usd("groq", 1_000_000, 500_000) == pytest.approx(1.5)


def test_unknown_usage_on_any_call_makes_tokens_null():
    meter = metrics.Meter()
    meter.add_generation(10, {"input_tokens": 5, "output_tokens": 1})
    meter.add_generation(10, None)
    m = meter.result("groq", "x")
    assert m["input_tokens"] is None and m["cost_usd"] is None and m["llm_calls"] == 2


def test_backend_failure_still_reports_retrieval_metrics(monkeypatch):
    from rag import rag
    monkeypatch.setattr(rag, "retrieve", lambda q, top_k=5: fake_retrieve(q))
    monkeypatch.setattr(rag, "get_backend", lambda: (_ for _ in ()).throw(llm_backend.BackendError("no backend")))
    res = rag.answer("anything")
    assert res["error"] == "no backend"
    assert res["metrics"]["llm_calls"] == 0 and res["metrics"]["cost_usd"] is None


def test_metrics_log_can_be_turned_off(monkeypatch, tmp_path):
    monkeypatch.setenv("METRICS_LOG", "off")
    metrics.record("query", "q", {"total_ms": 1}, ok=True)
    assert metrics.log_path() is None


@pytest.mark.parametrize("data,expected", [
    ({"usage": {"prompt_tokens": 812, "completion_tokens": 64}, "choices": [{"message": {"content": " hi "}}]}, (812, 64)),
    ({"choices": [{"message": {"content": "hi"}}]}, (None, None)),
])
def test_chat_completion_usage_parsing(data, expected):
    class B: pass
    b = B()
    assert llm_backend._chat_completion_text(b, data) == "hi"
    assert (b.last_usage["input_tokens"], b.last_usage["output_tokens"]) == expected


def test_summary_percentiles_and_cost():
    lines = [
        {"endpoint": "agent", "ok": True, "retrieval_ms": r, "generation_ms": g, "total_ms": r + g,
         "input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.001}
        for r, g in [(10, 900), (12, 1100), (11, 1000), (50, 3000)]
    ]
    s = metrics.summarize(lines)["agent"]
    assert s["answers"] == 4 and s["generation_p50"] == 1050.0
    assert s["total_p95"] > s["total_p50"]
    assert s["total_cost_usd"] == pytest.approx(0.004) and s["avg_input_tokens"] == 1000
