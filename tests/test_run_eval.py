"""Resumable eval runs: a quota error stops the run without grading, --resume finishes the set."""
import json

import pytest

from eval import run_eval
from rag.llm_backend import BackendError

QUESTIONS = [
    {"question": f"q{i}", "expect_source_contains": "report", "expect_answer_contains": [f"a{i}"]}
    for i in range(1, 5)
]


class FakeBackend:
    name = "fake"
    model = "fake-1"

    def __init__(self, quota_after=None):
        self.calls = 0
        self.quota_after = quota_after
        self.last_usage = {"input_tokens": 10, "output_tokens": 2}

    def generate(self, prompt):
        self.calls += 1
        if self.quota_after is not None and self.calls > self.quota_after:
            raise BackendError('Groq API error 429: {"error":"Rate limit reached"}')
        # prompt is "Question: qN"; answer with that question's expected term
        return "a" + prompt.removeprefix("Question: q")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    qpath = tmp_path / "questions.json"
    qpath.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    out = tmp_path / "results.json"
    monkeypatch.setattr(run_eval, "QUESTIONS_PATH", qpath)
    monkeypatch.setattr(run_eval, "results_path", lambda agent: out)
    monkeypatch.setattr(run_eval, "retrieve",
                        lambda question, top_k=5: [{"source": "report.pdf", "loc": "p1", "text": "a1 a2 a3 a4"}])
    monkeypatch.setattr(run_eval, "build_prompt", lambda question, chunks: f"Question: {question}")

    def use(backend):
        monkeypatch.setattr(run_eval, "get_backend", lambda: backend)
    return out, use


def test_is_quota_error():
    assert run_eval.is_quota_error('Groq API error 429: {"error": "rate limit"}')
    assert not run_eval.is_quota_error("Groq API error 401: bad key")
    assert not run_eval.is_quota_error(None)


def test_quota_error_stops_run_and_leaves_rest_ungraded(setup):
    out, use = setup
    backend = FakeBackend(quota_after=2)
    use(backend)
    run_eval.run()
    results = json.loads(out.read_text(encoding="utf-8"))
    assert [r["question"] for r in results] == ["q1", "q2"]
    assert all(r["answer_ok"] for r in results)
    assert backend.calls == 3  # stopped at the first 429; q4 never sent


def test_resume_runs_only_ungraded_questions(setup):
    out, use = setup
    use(FakeBackend(quota_after=2))
    run_eval.run()
    backend = FakeBackend()
    use(backend)
    run_eval.run(resume=True)
    results = json.loads(out.read_text(encoding="utf-8"))
    assert [r["question"] for r in results] == ["q1", "q2", "q3", "q4"]
    assert all(r["answer_ok"] for r in results)
    assert backend.calls == 2


def test_limit_caps_new_questions(setup):
    out, use = setup
    backend = FakeBackend()
    use(backend)
    run_eval.run(limit=1)
    assert backend.calls == 1
    run_eval.run(resume=True, limit=2)
    assert backend.calls == 3
    assert len(json.loads(out.read_text(encoding="utf-8"))) == 3


def test_without_resume_starts_over(setup):
    out, use = setup
    use(FakeBackend())
    run_eval.run(limit=2)
    backend = FakeBackend()
    use(backend)
    run_eval.run(limit=1)
    assert backend.calls == 1
    assert [r["question"] for r in json.loads(out.read_text(encoding="utf-8"))] == ["q1"]
