"""LLM provider abstraction: Anthropic, Ollama, or none (deterministic fallback).

Contract: `complete()` returns the model's text or raises `AIError`. Callers
(ai.skills) handle JSON parsing/validation and fall back deterministically,
so providers stay dumb and honest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from ..config import Settings, AI_ANTHROPIC, AI_OLLAMA

TIMEOUT = httpx.Timeout(45.0, connect=10.0)


class AIError(Exception):
    pass


class LLMProvider(ABC):
    name: str = "none"

    @abstractmethod
    def complete(self, system: str, user: str, *, max_tokens: int = 1200) -> str: ...


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.anthropic.com") -> None:
        self._api_key = api_key
        self.model = model
        self._base_url = base_url.rstrip("/")

    def complete(self, system: str, user: str, *, max_tokens: int = 1200) -> str:
        try:
            resp = httpx.post(
                f"{self._base_url}/v1/messages",
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "temperature": 0.2,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
                timeout=TIMEOUT,
            )
        except httpx.HTTPError as exc:
            raise AIError(f"anthropic request failed: {exc}") from exc
        if resp.status_code != 200:
            raise AIError(f"anthropic HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        text = "".join(parts).strip()
        if not text:
            raise AIError("anthropic returned no text")
        return text


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self.model = model

    def complete(self, system: str, user: str, *, max_tokens: int = 1200) -> str:
        try:
            resp = httpx.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": max_tokens},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=TIMEOUT,
            )
        except httpx.HTTPError as exc:
            raise AIError(f"ollama request failed: {exc}") from exc
        if resp.status_code != 200:
            raise AIError(f"ollama HTTP {resp.status_code}: {resp.text[:300]}")
        text = (resp.json().get("message") or {}).get("content", "").strip()
        if not text:
            raise AIError("ollama returned no text")
        return text


def pick_provider(settings: Settings) -> LLMProvider | None:
    """None means: use the deterministic fallback for every AI skill."""
    if settings.ai_provider == AI_ANTHROPIC and settings.anthropic_api_key:
        return AnthropicProvider(
            settings.anthropic_api_key, settings.ai_model, settings.anthropic_base_url
        )
    if settings.ai_provider == AI_OLLAMA and settings.ollama_base_url:
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
    return None
