"""Talks to the MCP server through a real MCP client over the in-memory transport, so these
tests cover the protocol layer (tool listing, schemas, errors, resources), not just the
Python functions underneath. Retrieval and the database are faked; no index is needed."""
import json

import anyio
import pytest
from mcp.client import Client

from rag import eval_db, mcp_server, tools


def fake_retrieve(question, top_k=5, mode=None):
    return [
        {"id": f"c{i}", "text": f"{mode or 'default'} text {i}", "source": "report.pdf", "loc": f"page {i}", "distance": 0.1}
        for i in range(top_k)
    ]


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.setattr("rag.rag.retrieve", fake_retrieve)
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([
        {"question": "Q1?", "expect_source_contains": "report", "expect_answer_contains": ["0.954"]},
        {"question": "Q2?", "expect_source_contains": "missing.pdf", "expect_answer_contains": ["x"]},
    ]), encoding="utf-8")
    db = tmp_path / "eval.sqlite"
    eval_db.build(db_path=db, questions_path=questions, retrieve_fn=fake_retrieve)
    monkeypatch.setattr(tools, "EVAL_DB_PATH", db)


def run(coro_fn):
    async def main():
        async with Client(mcp_server.server) as client:
            return await coro_fn(client)
    return anyio.run(main)


def payload(result):
    assert not result.is_error, result
    return json.loads(result.content[0].text)


def test_lists_both_tools_as_read_only():
    async def go(client):
        return (await client.list_tools()).tools
    listed = {t.name: t for t in run(go)}
    assert set(listed) == {"search_documents", "query_eval_results"}
    for t in listed.values():
        assert t.annotations.read_only_hint is True
    assert "query" in listed["search_documents"].input_schema["required"]


def test_search_documents_returns_chunks_and_passes_mode():
    async def go(client):
        return await client.call_tool("search_documents", {"query": "R2 at Bunchgrass", "top_k": 3, "mode": "rerank"})
    chunks = payload(run(go))["chunks"]
    assert len(chunks) == 3
    assert chunks[0]["text"].startswith("rerank")
    assert set(chunks[0]) == {"id", "source", "loc", "text"}


@pytest.mark.parametrize("args", [
    {"query": "   "},
    {"query": "x", "top_k": 50},
    {"query": "x", "mode": "bogus"},
])
def test_search_documents_bad_input_is_a_tool_error(args):
    async def go(client):
        return await client.call_tool("search_documents", args)
    assert run(go).is_error


def test_query_eval_results_runs_a_select():
    async def go(client):
        return await client.call_tool("query_eval_results", {"sql": "SELECT COUNT(*) FROM eval_questions"})
    assert payload(run(go))["rows"] == [[2]]


@pytest.mark.parametrize("sql", ["DELETE FROM eval_questions", "SELECT 1; DROP TABLE eval_questions"])
def test_query_eval_results_refuses_writes(sql):
    async def go(client):
        return await client.call_tool("query_eval_results", {"sql": sql})
    assert run(go).is_error


def test_schema_resource_describes_the_tables():
    async def go(client):
        return await client.read_resource("eval://schema")
    text = run(go).contents[0].text
    assert "eval_questions" in text and "eval_retrieval" in text
