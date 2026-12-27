"""MCP server exposing the assistant's retrieval and evaluation tools to any MCP client
(Claude Desktop, Cursor, VS Code, the MCP Inspector, or another agent).

It wraps the same functions the built-in agent uses (rag/tools.py), so validation, the
top_k limit and the three-layer read-only SQL protection apply unchanged.

Tools:
  search_documents(query, top_k=5, mode=None)  hybrid retrieval over the report and slides
  query_eval_results(sql)                       one read-only SELECT over the eval database
Resources:
  eval://schema   the eval database schema, so a client can write valid SQL
  docs://sources  the indexed documents and how many chunks each has

Run:
  python -m rag.mcp_server                      # stdio, for desktop clients
  python -m rag.mcp_server --http --port 8765   # streamable HTTP
"""
import argparse
from collections import Counter

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import store, tools
from .eval_db import SCHEMA
from .retrieval import MODES

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

server = MCPServer(
    name="streamflow-rag",
    version="2.0.0",
    log_level="WARNING",  # stderr only; INFO would log every model-hub request
    instructions=(
        "Search a hydrology report on LSTM streamflow prediction with Dual Adaptive Conformal "
        "Prediction (DACP), plus its slide decks and training script. Use search_documents for "
        "facts and cite the returned source and loc. Use query_eval_results for questions about "
        "the assistant's own evaluation results; read eval://schema first."
    ),
)


def _unwrap(result: dict) -> dict:
    """tools.* return {"ok": False, "error": ...} on bad input; surface that as an MCP tool error."""
    if not result.get("ok"):
        raise ToolError(result.get("error", "tool failed"))
    result = dict(result)
    result.pop("ok")
    return result


@server.tool(annotations=READ_ONLY)
def search_documents(query: str, top_k: int = 5, mode: str | None = None) -> dict:
    """Retrieve the most relevant chunks from the report, slides and training script.

    Args:
        query: what to look for, in natural language or exact terms (e.g. "k_adap", "0.954").
        top_k: number of chunks to return, 1 to 10.
        mode: "hybrid" (default, vector + keyword), "dense" (vector only) or "rerank"
            (hybrid re-scored by a cross-encoder: most accurate, ~2 s slower).
    """
    if mode is not None and mode not in MODES:
        raise ToolError(f"mode must be one of {list(MODES)}")

    def retrieve_fn(q, top_k):
        from .rag import retrieve
        return retrieve(q, top_k=top_k, mode=mode)

    return _unwrap(tools.search_documents({"query": query, "top_k": top_k}, retrieve_fn=retrieve_fn))


@server.tool(annotations=READ_ONLY)
def query_eval_results(sql: str) -> dict:
    """Run one read-only SQL SELECT over the evaluation database (questions, expected
    sources and terms, and whether retrieval found them). Returns at most 50 rows.
    Read the eval://schema resource for table and column names."""
    return _unwrap(tools.query_eval_results({"sql": sql}))


@server.resource("eval://schema", mime_type="text/plain", description="SQLite schema of the evaluation database")
def eval_schema() -> str:
    return SCHEMA.strip()


@server.resource("docs://sources", mime_type="text/plain", description="Indexed documents and chunk counts")
def doc_sources() -> str:
    metas = store.get_collection().get(include=["metadatas"])["metadatas"]
    counts = Counter(m["source"] for m in metas)
    if not counts:
        return "No documents indexed; run `python -m rag.ingest`."
    return "\n".join(f"{source}: {n} chunks" for source, n in sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description="Streamflow RAG MCP server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.http:
        server.run("streamable-http", port=args.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
