from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Protocol, Sequence

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[misc, assignment]

from enterpriserag.stores import HashEmbedder

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemma-4-31b-it"
GEMINI_MODELS: tuple[str, ...] = (
    GEMINI_DEFAULT_MODEL,
    "gemma-4-26b-a4b-it",
)
GEMINI_TIMEOUT_S = float(os.environ.get("GEMINI_TIMEOUT", "20"))
GEMINI_MAX_RETRIES = int(os.environ.get("GEMINI_MAX_RETRIES", "0"))
GEMINI_MAX_TOKENS = 600
GEMINI_FAILOVER = 2

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
OLLAMA_DEFAULT_MODEL = "qwen2.5:3b"
OLLAMA_TIMEOUT_S = float(os.environ.get("OLLAMA_TIMEOUT", "300"))
OLLAMA_MAX_RETRIES = int(os.environ.get("OLLAMA_MAX_RETRIES", "0"))
OLLAMA_MAX_TOKENS = int(os.environ.get("OLLAMA_MAX_TOKENS", "600"))
OLLAMA_NUM_THREAD = int(os.environ.get("OLLAMA_NUM_THREAD", "4"))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "4096"))
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "-1")
EXTRACTIVE_MODEL = "extractive"
_EXTRACTIVE_ALIASES = frozenset({EXTRACTIVE_MODEL, "offline", "stub"})


class CloudLlmError(RuntimeError):
    """Raised when Gemini is missing or every configured model fails."""


class LlmClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class OllamaLlm:
    """OpenAI-compatible client against the local Ollama API."""

    model: str = OLLAMA_DEFAULT_MODEL
    base_url: str = OLLAMA_BASE_URL
    _client: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if OpenAI is None:
            raise CloudLlmError(
                "Ollama is configured, but the OpenAI-compatible Python client is missing. "
                "Run: python3 -m pip install 'enterpriserag[llm]'. "
                "For a no-network score, use --model extractive or bench quickstart."
            )
        self._client = OpenAI(
            api_key="ollama",
            base_url=self.base_url,
            timeout=OLLAMA_TIMEOUT_S,
            max_retries=OLLAMA_MAX_RETRIES,
        )

    def complete(self, system: str, user: str) -> str:
        try:
            response = self._client.chat.completions.create(  # type: ignore[union-attr]
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,
                max_tokens=OLLAMA_MAX_TOKENS,
                extra_body={
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                    "options": {
                        "num_ctx": OLLAMA_NUM_CTX,
                        "num_thread": OLLAMA_NUM_THREAD,
                    },
                },
            )
        except Exception as exc:
            raise CloudLlmError(
                f"Ollama {self.model} failed at {self.base_url}: {exc}"
            ) from exc
        content = response.choices[0].message.content
        return content or ""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return HashEmbedder().embed(texts)


@dataclass
class ExtractiveLlm:
    """Network-free generator used by the offline quickstart and CI.

    Empty completions make the planner fall back to heuristics and make the
    synthesizer return retrieved evidence sentences. Scoring stays local and
    deterministic. This is a baseline system under test, not a leaderboard model.
    """

    model: str = EXTRACTIVE_MODEL

    def complete(self, system: str, user: str) -> str:
        del system, user
        return ""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return HashEmbedder().embed(texts)


@dataclass
class GeminiLlm:
    """OpenAI-compatible client against the Gemini API."""

    api_key: str
    models: tuple[str, ...] = GEMINI_MODELS
    last_model: str = field(default="", init=False)
    _client: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if OpenAI is None:
            raise CloudLlmError(
                "Gemini is configured, but the OpenAI-compatible Python client is missing. "
                "Run: python3 -m pip install 'enterpriserag[llm]'"
            )
        self._lock = threading.Lock()
        # The OpenAI SDK retries timeouts by default (max_retries=2). Combined with a
        # 90s read timeout that is 4+ minutes of silence per hung Gemini call.
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=GEMINI_BASE_URL,
            timeout=GEMINI_TIMEOUT_S,
            max_retries=GEMINI_MAX_RETRIES,
        )

    def complete(self, system: str, user: str) -> str:
        errors: list[str] = []
        with self._lock:
            models = self.models
            if self.last_model:
                models = (self.last_model, *tuple(model for model in models if model != self.last_model))
        for model in models[:GEMINI_FAILOVER]:
            try:
                response = self._client.chat.completions.create(  # type: ignore[union-attr]
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0,
                    max_tokens=GEMINI_MAX_TOKENS,
                )
                with self._lock:
                    self.last_model = model
                content = response.choices[0].message.content
                return content or ""
            except CloudLlmError:
                raise
            except Exception as exc:
                errors.append(f"{model}: {exc}")
                print(f"gemini {model} failed: {exc}", file=sys.stderr, flush=True)
        detail = "\n".join(errors) if errors else "no models configured"
        raise CloudLlmError(f"Gemini failed for all models:\n{detail}")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return HashEmbedder().embed(texts)


def gemini_model_list(preferred: str | None = None) -> tuple[str, ...]:
    primary = preferred or os.environ.get("GEMINI_MODEL", GEMINI_DEFAULT_MODEL)
    ordered: list[str] = []
    for model in (primary, *GEMINI_MODELS):
        if model and model not in ordered:
            ordered.append(model)
    return tuple(ordered)


def resolved_model(model: str | None = None) -> str:
    env_backend = os.environ.get("ENTERPRISERAG_LLM", "").strip()
    chosen = (model or env_backend or os.environ.get("OLLAMA_MODEL", "") or OLLAMA_DEFAULT_MODEL).strip()
    return chosen or OLLAMA_DEFAULT_MODEL


def is_extractive_model(model: str | None = None) -> bool:
    return resolved_model(model).lower() in _EXTRACTIVE_ALIASES


def make_llm(model: str | None = None) -> LlmClient:
    chosen = resolved_model(model)
    if chosen.lower() in _EXTRACTIVE_ALIASES:
        return ExtractiveLlm(model=EXTRACTIVE_MODEL)
    os.environ["OLLAMA_MODEL"] = chosen
    return OllamaLlm(model=chosen)

    # Cloud models are intentionally disabled while benchmarks run on local Ollama.
    # key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    # if not key:
    #     raise CloudLlmError("GEMINI_API_KEY is not set")
    # return GeminiLlm(api_key=key, models=gemini_model_list())


def parse_json_object(text: str) -> dict[str, object]:
    blob = text.strip()
    start = blob.find("{")
    end = blob.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        payload = json.loads(blob[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def parse_json_array(text: str) -> list[object]:
    blob = text.strip()
    start = blob.find("[")
    end = blob.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        payload = json.loads(blob[start : end + 1])
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else {}
