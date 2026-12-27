"""Pluggable generation backends so the assistant runs on whatever you have: a free local
Ollama model (zero cost) or an API key you already hold (Anthropic / OpenAI / Groq).

After each generate() call a backend exposes `last_usage` ({"input_tokens", "output_tokens"},
from the provider's own usage report) for rag/metrics.py.

Backend is chosen by LLM_PROVIDER env var ("ollama" | "anthropic" | "openai" | "groq"),
or auto-detected from whichever API key is set, falling back to Ollama.
"""
import os
import time

import requests

MAX_RETRIES = 3
MAX_RETRY_WAIT_SECONDS = 65
_sleep = time.sleep


class BackendError(RuntimeError):
    pass


def _retry_wait(response, attempt: int) -> float:
    try:
        wait = float(response.headers.get("retry-after", ""))
    except (TypeError, ValueError):
        wait = 2.0 ** (attempt + 1)
    return min(wait, MAX_RETRY_WAIT_SECONDS)


def _post_with_retry(url: str, **kwargs):
    """POST that waits and retries on rate limits (429), temporary server errors and network
    failures (DNS, dropped connection, timeout). A network failure that outlasts the retries
    becomes a BackendError, so one bad request fails one answer instead of crashing the caller."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.post(url, **kwargs)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            if attempt == MAX_RETRIES:
                raise BackendError(f"network error calling {url.split('/')[2]}: {type(e).__name__}") from e
            _sleep(2.0 ** (attempt + 1))
            continue
        if response.status_code not in (429, 500, 502, 503) or attempt == MAX_RETRIES:
            return response
        _sleep(_retry_wait(response, attempt))
    return response


def _chat_completion_text(backend, data: dict) -> str:
    """Text of an OpenAI-style chat completion; records its token usage on the backend."""
    usage = data.get("usage") or {}
    backend.last_usage = {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens")}
    return data["choices"][0]["message"]["content"].strip()


def _require_key(env_var: str) -> str:
    value = os.getenv(env_var)
    if not value:
        raise BackendError(f"{env_var} is not set.")
    return value


class OllamaBackend:
    name = "ollama"

    def __init__(self):
        self.model = os.getenv("OLLAMA_MODEL", "llama3.1")
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    def _unreachable(self):
        return BackendError(
            "Could not reach Ollama at "
            f"{self.host}. Install it from https://ollama.com, run "
            f"`ollama pull {self.model}`, and make sure `ollama serve` is running."
        )

    def health_check(self):
        try:
            requests.get(f"{self.host}/api/tags", timeout=2).raise_for_status()
            return True
        except requests.exceptions.RequestException:
            return False

    def generate(self, prompt: str) -> str:
        try:
            r = requests.post(
                f"{self.host}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=120,
            )
            r.raise_for_status()
        except requests.exceptions.ConnectionError as e:
            raise self._unreachable() from e
        data = r.json()
        self.last_usage = {"input_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count")}
        return data["response"].strip()


class AnthropicBackend:
    name = "anthropic"

    def __init__(self):
        self.api_key = _require_key("ANTHROPIC_API_KEY")
        self.model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

    def generate(self, prompt: str) -> str:
        r = _post_with_retry(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 800,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=120,
        )
        if r.status_code >= 400:
            raise BackendError(f"Anthropic API error {r.status_code}: {r.text}")
        data = r.json()
        usage = data.get("usage") or {}
        self.last_usage = {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}
        return data["content"][0]["text"].strip()


class OpenAIBackend:
    name = "openai"

    def __init__(self):
        self.api_key = _require_key("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def generate(self, prompt: str) -> str:
        r = _post_with_retry(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 800,
            },
            timeout=120,
        )
        if r.status_code >= 400:
            raise BackendError(f"OpenAI API error {r.status_code}: {r.text}")
        return _chat_completion_text(self, r.json())


class GroqBackend:
    name = "groq"

    def __init__(self):
        self.api_key = _require_key("GROQ_API_KEY")
        self.model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

    def _payload(self, prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
        }
        if self.model.startswith("openai/gpt-oss"):
            # Reasoning models spend hidden tokens thinking; keep that small so the visible
            # answer is not cut off by max_tokens.
            payload["reasoning_effort"] = "low"
        return payload

    def generate(self, prompt: str) -> str:
        r = _post_with_retry(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=self._payload(prompt),
            timeout=120,
        )
        if r.status_code >= 400:
            raise BackendError(f"Groq API error {r.status_code}: {r.text}")
        return _chat_completion_text(self, r.json())


_BACKENDS = {
    "ollama": OllamaBackend,
    "anthropic": AnthropicBackend,
    "openai": OpenAIBackend,
    "groq": GroqBackend,
}


def get_backend():
    provider = os.getenv("LLM_PROVIDER", "").lower().strip()
    if not provider:
        if os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("GROQ_API_KEY"):
            provider = "groq"
        else:
            provider = "ollama"

    if provider not in _BACKENDS:
        raise BackendError(f"Unknown LLM_PROVIDER '{provider}'. Choose from {list(_BACKENDS)}.")
    return _BACKENDS[provider]()
