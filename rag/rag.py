"""Core retrieve-then-generate logic, shared by the Flask app and the eval script."""
import os

from . import metrics, retrieval
from .llm_backend import get_backend, BackendError

SYSTEM_PROMPT = """You are a research assistant answering questions about a hydrology \
report on LSTM streamflow prediction with Dual Adaptive Conformal Prediction (DACP) \
uncertainty quantification, plus its companion slide decks and training script.

Rules:
- Answer using ONLY the provided context chunks. Do not use outside knowledge.
- After every factual claim, cite the chunk it came from like [1], [2], etc., matching \
the numbered context blocks below.
- If the context does not contain the answer, say so explicitly instead of guessing."""


def retrieve(question: str, top_k: int = 5, mode: str | None = None, dedupe: bool | None = None):
    """Top-k chunks for a question. Strategy comes from the arguments, else RETRIEVAL_MODE
    (dense | hybrid | rerank) and RETRIEVAL_DEDUPE (1/0) in the environment."""
    mode = mode or os.getenv("RETRIEVAL_MODE", "hybrid").lower().strip()
    if dedupe is None:
        dedupe = os.getenv("RETRIEVAL_DEDUPE", "1").strip() in ("1", "true", "yes")
    return retrieval.retrieve(question, top_k=top_k, mode=mode, dedupe=dedupe)


def build_prompt(question: str, chunks: list) -> str:
    context = "\n\n".join(
        f"[{i + 1}] (source: {c['source']}, {c['loc']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    return (
        f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\n"
        f"Question: {question}\n\nAnswer, with inline [n] citations:"
    )


def answer(question: str, top_k: int = 5):
    meter = metrics.Meter()
    chunks = meter.wrap_retrieve(retrieve)(question, top_k=top_k)
    prompt = build_prompt(question, chunks)
    provider = model = None
    try:
        backend = get_backend()
        provider, model = backend.name, getattr(backend, "model", None)
        text = meter.wrap_backend(backend).generate(prompt)
        error = None
    except BackendError as e:
        text = None
        error = str(e)
    m = meter.result(provider, model)
    metrics.record("query", question, m, ok=error is None)
    return {"question": question, "chunks": chunks, "answer": text, "error": error, "metrics": m}
