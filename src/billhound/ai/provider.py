"""LLM provider abstraction: Anthropic, Ollama, or none (deterministic fallback).

Contract: `generate()` returns a `Completion` (the model's text, who answered,
tokens, stop reason, estimated cost, whether a JSON schema held the reply) or
raises `AIError`; `complete()` is the same call returning just the text.
Callers (ai.skills) handle JSON parsing/validation and fall back
deterministically, so providers stay dumb and honest. They are not silent,
though: each failure is logged once (HTTP status and error type only, never
prompt text) and kept with a timestamp, and `health()` reports it without
calling the model.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Optional

import anthropic
import httpx

from ..config import Settings, AI_ANTHROPIC, AI_OLLAMA
from ..core.models import AI_BRANDS
from . import pricing

if TYPE_CHECKING:
    from .schemas import OutputSchema

log = logging.getLogger("billhound.ai")

TIMEOUT = httpx.Timeout(45.0, connect=10.0)

ANTHROPIC_API = "https://api.anthropic.com"
# Server-side refusal fallback: on a policy decline the Claude API re-runs the
# request on a model it picks by refusal category ("default"). The Claude API
# offers it; a proxy or mock behind ANTHROPIC_BASE_URL may not, so those get a
# plain Messages request.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: The models Anthropic documents the "default" form for on the Claude API.
#: Every other model gets a plain Messages request: Claude Haiku 5.5 has no
#: server-side fallback ("default" leaves a declined request declined), and
#: an older or unlisted model may not take the beta at all.
FALLBACK_MODELS = frozenset({
    "claude-fable-5-1",
    "claude-mythos-5-1",
    "claude-fable-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
})
# Current Claude models think before answering, and thinking counts toward
# max_tokens even though it isn't returned. A floor keeps a short think from
# starving the JSON reply; output tokens are billed as used, not as budgeted.
MIN_MAX_TOKENS = 2048
# Still-served models that reject output_config.effort with a 400.
_NO_EFFORT_MODELS = ("claude-haiku-4-5", "claude-sonnet-4-5")

TRUNCATED = "max_tokens"


@dataclass(frozen=True)
class Completion:
    """One provider reply, measured (ai.skills adds these up per skill run).

    ``model`` is who answered: the Claude API's server-side refusal fallback
    may hand a request to another model. Tokens are None when the provider
    reported none; ``cost_usd`` is None when tokens or a price are missing.
    """

    text: str
    model: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    stop_reason: Optional[str] = None
    cost_usd: Optional[Decimal] = None
    schema_enforced: bool = False


class AIError(Exception):
    """A provider call failed.

    `retryable` says whether sending the request again might succeed: rate
    limits, overload, network trouble, a truncated reply. A bad key, an
    unknown model, an invalid request or a refusal fails the same way again.
    `completion` is the reply that failed (a refusal, a cut-off or empty
    reply), kept for what it cost; None when no reply came back.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: str = "error",
        status: Optional[int] = None,
        retryable: bool = True,
        completion: Optional[Completion] = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retryable = retryable
        self.completion = completion

    @property
    def truncated(self) -> bool:
        """The reply hit the token budget; a bigger budget may fix it."""
        return self.kind == TRUNCATED


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LLMProvider(ABC):
    name: str = "none"
    model: str = ""
    last_error: Optional[dict] = None
    last_ok_at: Optional[str] = None
    _last_call_ok: Optional[bool] = None

    @abstractmethod
    def complete(self, system: str, user: str, *, max_tokens: int = 1200) -> str: ...

    def generate(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1200,
        schema: Optional["OutputSchema"] = None,
    ) -> Completion:
        """`complete()`, as a Completion. Providers that report usage (and can
        hold a reply to ``schema``) override this; the default knows only the
        text and the configured model, and ignores the schema."""
        text = self.complete(system, user, max_tokens=max_tokens)
        return Completion(text=text, model=self.model or self.name)

    def health(self) -> dict:
        """Snapshot for /api/status. Never calls the model, so it stays cheap.

        ok is None until the first call, then whether the latest call worked.
        """
        error = dict(self.last_error) if self.last_error else None
        return {"ok": self._last_call_ok, "last_ok_at": self.last_ok_at, "last_error": error}

    def check(self) -> None:
        """Verify the connection without generating anything, recording the
        outcome as health() reports it. Providers that cannot do that cheaply
        leave health untouched (it reads "not checked yet" until a real call)."""
        return None

    def _succeeded(self) -> None:
        self._last_call_ok = True
        self.last_ok_at = _now()

    def _failed(self, err: AIError) -> AIError:
        """Log and record a failure, then hand it back for `raise`."""
        status = f"HTTP {err.status}" if err.status is not None else "no HTTP status"
        log.warning(
            "billhound: AI provider %s (%s) failed: %s, %s%s",
            self.name, self.model, err.kind, status, "" if err.retryable else ", not retryable",
        )
        self._last_call_ok = False
        self.last_error = {
            "at": _now(),
            "kind": err.kind,
            "status": err.status,
            "retryable": err.retryable,
            "message": str(err),
        }
        return err


# Most specific first. APITimeoutError subclasses APIConnectionError.
_PERMANENT = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
    anthropic.BadRequestError,
)
_TRANSIENT = (anthropic.RateLimitError, anthropic.InternalServerError)


def _anthropic_error(exc: anthropic.AnthropicError) -> AIError:
    """Map an SDK exception to an AIError carrying status and retryability."""
    if isinstance(exc, anthropic.APITimeoutError):
        return AIError("anthropic request timed out", kind="timeout")
    if isinstance(exc, anthropic.APIConnectionError):
        return AIError("anthropic connection failed", kind="connection_error")
    if isinstance(exc, anthropic.APIStatusError):
        kind = exc.type or type(exc).__name__
        if isinstance(exc, _PERMANENT):
            retryable = False
        elif isinstance(exc, _TRANSIENT):
            retryable = True
        else:  # other 4xx (402, 413, 422, ...) fail the same way again
            retryable = exc.status_code in (408, 409, 429) or exc.status_code >= 500
        return AIError(
            f"anthropic HTTP {exc.status_code} {kind}",
            kind=kind,
            status=exc.status_code,
            retryable=retryable,
        )
    return AIError(f"anthropic client error ({type(exc).__name__})", kind=type(exc).__name__, retryable=False)


def _tokens(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage_parts(usage: Any, requested: str, served_by: str) -> list[tuple[str, int, int]]:
    """(model, input tokens, output tokens) per billed attempt of one reply.

    With a server-side refusal fallback, ``usage.iterations`` is the billing
    record: a ``message`` entry per hop the requested model ran (a declined
    one included) and a ``fallback_message`` entry, naming its model, for the
    hop that served the reply. Without one, the top-level usage is the whole
    bill, at the rates of the model that answered.
    """
    if usage is None:
        return []
    parts = []
    for item in getattr(usage, "iterations", None) or []:
        if getattr(item, "type", None) in ("message", "fallback_message"):
            model = getattr(item, "model", None) or requested
            parts.append((
                str(model),
                _tokens(getattr(item, "input_tokens", None)),
                _tokens(getattr(item, "output_tokens", None)),
            ))
    if parts:
        return parts
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return [(served_by, input_tokens, output_tokens)]
    return []


class AnthropicProvider(LLMProvider):
    """Claude through the official SDK.

    Requests carry no temperature/top_p/top_k: current models, the default
    claude-sonnet-5-5 included, reject non-default sampling with a 400. Effort
    is "low" because these are short extraction and drafting tasks; at low
    effort the model skips thinking on most of them.

    On the Claude API itself, a model in FALLBACK_MODELS (the default
    claude-sonnet-5-5 among them) also asks for the server-side refusal
    fallback; any other model, or any gateway, gets a plain Messages request.

    Given a schema (ai.schemas), the request asks for structured outputs
    (``output_config.format``): the API holds the reply to that JSON schema.
    A model or gateway that answers such a request with a 400 gets the same
    request once more without the schema; when that works, this provider
    stops sending schemas (one warning says so) and drafts with prompt-only
    JSON, as before structured outputs, instead of failing every draft.
    """

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = ANTHROPIC_API,
        *,
        client: Any = None,
    ) -> None:
        self.model = model
        base_url = base_url.rstrip("/")
        #: The Claude API itself, not a gateway behind ANTHROPIC_BASE_URL.
        self._claude_api = base_url.lower() == ANTHROPIC_API
        #: Whether requests carry fallbacks="default" (and its beta header).
        self._server_fallback = self._claude_api and model in FALLBACK_MODELS
        #: Whether this model and endpoint take structured outputs: None until
        #: a schema'd request answers, False once one was refused.
        self.structured_outputs: Optional[bool] = None
        # `client` lets tests pass a fake exposing messages.create and
        # beta.messages.create; building the real one makes no network call.
        self._client = client if client is not None else anthropic.Anthropic(
            api_key=api_key, base_url=base_url, timeout=45.0, max_retries=1
        )

    def complete(self, system: str, user: str, *, max_tokens: int = 1200) -> str:
        return self.generate(system, user, max_tokens=max_tokens).text

    def _create(self, request: dict[str, Any]) -> Any:
        if self._server_fallback:
            return self._client.beta.messages.create(**request, betas=[FALLBACK_BETA], fallbacks="default")
        return self._client.messages.create(**request)

    def generate(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1200,
        schema: Optional["OutputSchema"] = None,
    ) -> Completion:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, MIN_MAX_TOKENS),
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        config: dict[str, Any] = {}
        if not self.model.startswith(_NO_EFFORT_MODELS):
            config["effort"] = "low"
        structured = schema is not None and self.structured_outputs is not False
        if structured:
            config["format"] = schema.format  # pre-built once (ai.schemas)
        if config:
            request["output_config"] = config
        try:
            try:
                message = self._create(request)
            except anthropic.BadRequestError:
                if not structured:
                    raise
                message = self._create(self._without_schema(request))
                structured = False
                self.structured_outputs = False
                log.warning(
                    "billhound: AI provider %s (%s) refused structured outputs (HTTP 400); "
                    "drafting with prompt-only JSON from now on",
                    self.name, self.model,
                )
        except anthropic.AnthropicError as exc:
            raise self._failed(_anthropic_error(exc)) from exc
        if structured:
            self.structured_outputs = True

        try:
            stop_reason = message.stop_reason
            # Read blocks by type: replies can open with an empty thinking block,
            # and a server-side fallback adds a "fallback" marker block.
            text = "".join(b.text for b in (message.content or []) if b.type == "text").strip()
        except (AttributeError, TypeError) as exc:
            raise self._failed(
                AIError("anthropic returned an unexpected response", kind="bad_response", retryable=False)
            ) from exc
        served_by = str(getattr(message, "model", None) or self.model)
        parts = _usage_parts(getattr(message, "usage", None), self.model, served_by)
        reply = Completion(
            text=text,
            model=served_by,
            input_tokens=sum(p[1] for p in parts) if parts else None,
            output_tokens=sum(p[2] for p in parts) if parts else None,
            stop_reason=stop_reason,
            cost_usd=pricing.estimate(parts) if parts else None,
            schema_enforced=structured,
        )
        if stop_reason == "refusal":
            category = getattr(message.stop_details, "category", None) or "uncategorized"
            raise self._failed(
                AIError(f"anthropic declined ({category})", kind="refusal", retryable=False, completion=reply)
            )
        if stop_reason == "max_tokens":
            raise self._failed(
                AIError("anthropic reply was cut off at max_tokens", kind=TRUNCATED, completion=reply)
            )
        if not text:
            raise self._failed(AIError("anthropic returned no text", kind="empty_reply", completion=reply))
        self._succeeded()
        return reply

    @staticmethod
    def _without_schema(request: dict[str, Any]) -> dict[str, Any]:
        retry = dict(request)
        config = {k: v for k, v in request.get("output_config", {}).items() if k != "format"}
        if config:
            retry["output_config"] = config
        else:
            retry.pop("output_config", None)
        return retry

    def check(self) -> None:
        """One Models API read (GET /v1/models/{model}): free, no tokens, and it
        answers whether the Claude API accepts this key for this model. Run once
        at startup so the status pill is truthful before the first draft.

        Only against the Claude API itself: a gateway behind ANTHROPIC_BASE_URL
        may not serve the Models API, and its 404 would say nothing about
        whether drafting works there.
        """
        if not self._claude_api:
            return
        try:
            self._client.with_options(timeout=10.0, max_retries=0).models.retrieve(self.model)
        except anthropic.AnthropicError as exc:
            self._failed(_anthropic_error(exc))
            return
        self._succeeded()


class OllamaProvider(LLMProvider):
    """A local model through Ollama's /api/chat (plain httpx; this is not Claude).

    "format": "json" makes Ollama constrain the reply to JSON, and "think":
    false keeps thinking models such as the default qwen3:8b from spending the
    num_predict budget on a hidden trace before the answer.
    """

    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.model = model
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=TIMEOUT, transport=transport)

    def complete(self, system: str, user: str, *, max_tokens: int = 1200) -> str:
        return self.generate(system, user, max_tokens=max_tokens).text

    def generate(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1200,
        schema: Optional["OutputSchema"] = None,
    ) -> Completion:
        """One /api/chat call. ``schema`` is not sent: "format": "json" works
        on every Ollama release, so a local reply is prompt-shaped JSON, and
        its drafts are never tagged schema-enforced. A local model has no
        per-token charge (cost 0); Ollama's prompt_eval_count and eval_count
        are its token counts."""
        try:
            resp = self._http.post(
                "/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "format": "json",
                    "think": False,
                    "options": {"temperature": 0.2, "num_predict": max_tokens},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
        except httpx.TimeoutException as exc:
            raise self._failed(AIError("ollama request timed out", kind="timeout")) from exc
        except httpx.HTTPError as exc:
            raise self._failed(AIError("ollama request failed", kind="connection_error")) from exc
        if resp.status_code != 200:
            code = resp.status_code
            raise self._failed(
                AIError(
                    f"ollama HTTP {code}",
                    kind="http_error",
                    status=code,
                    retryable=code in (408, 429) or code >= 500,
                )
            )
        try:
            data = resp.json()
            text = ((data.get("message") or {}).get("content") or "").strip()
            done_reason = data.get("done_reason")
            input_tokens, output_tokens = data.get("prompt_eval_count"), data.get("eval_count")
            reply = Completion(
                text=text,
                model=str(data.get("model") or self.model),
                input_tokens=input_tokens if isinstance(input_tokens, int) else None,
                output_tokens=output_tokens if isinstance(output_tokens, int) else None,
                stop_reason=done_reason if isinstance(done_reason, str) else None,
                cost_usd=Decimal(0),
            )
        except (ValueError, AttributeError) as exc:
            raise self._failed(
                AIError("ollama returned an unexpected response", kind="bad_response", retryable=False)
            ) from exc
        if done_reason == "length":
            raise self._failed(AIError("ollama reply was cut off at num_predict", kind=TRUNCATED, completion=reply))
        if not text:
            raise self._failed(AIError("ollama returned no text", kind="empty_reply", completion=reply))
        self._succeeded()
        return reply


# ------------------------------------------------------------ status pill --
#: How the header pill names each provider.
_BRANDS = AI_BRANDS
#: Failures without an HTTP status, in words.
_FAILURE_WORDS = {
    "timeout": "timed out",
    "connection_error": "no connection",
    "refusal": "declined",
    TRUNCATED: "reply cut off",
    "empty_reply": "empty reply",
    "bad_response": "unexpected reply",
}


def failure_words(err: AIError) -> str:
    """A failure as the UI words it: "HTTP 401", or "timed out" without a status."""
    if err.status is not None:
        return f"HTTP {err.status}"
    return _FAILURE_WORDS.get(err.kind, err.kind.replace("_", " "))


def ai_status(provider: Optional[LLMProvider]) -> dict:
    """The AI brain as GET /api/status reports it. Cheap: never calls a model.

    ``state`` is "off" (no AI configured: every draft is a deterministic
    template), "untested" (configured, nothing checked or called yet),
    "connected" (the latest call or check worked) or "unavailable" (it failed,
    so drafts fall back to the templates until a call works again). ``label``
    is the header pill's text.
    """
    if provider is None:
        return {
            "provider": "deterministic", "model": None, "state": "off",
            "label": "Deterministic drafts (no AI key)",
            "ok": None, "last_ok_at": None, "last_error": None,
        }
    health = provider.health()
    brand = _BRANDS.get(provider.name, provider.name.title())
    error = health["last_error"]
    if health["ok"] is True:
        state, label = "connected", f"{brand} connected ({provider.model})"
    elif health["ok"] is False and error:
        status = error.get("status")
        kind = str(error.get("kind") or "error")
        why = f"HTTP {status}" if status is not None else _FAILURE_WORDS.get(kind, kind.replace("_", " "))
        state, label = "unavailable", f"AI unavailable ({why}) — deterministic drafts"
    else:
        state, label = "untested", f"{brand} configured ({provider.model}) · not checked yet"
    return {"provider": provider.name, "model": provider.model, "state": state, "label": label, **health}


def pick_provider(settings: Settings) -> LLMProvider | None:
    """None means: use the deterministic fallback for every AI skill."""
    if settings.ai_provider == AI_ANTHROPIC and settings.anthropic_api_key:
        return AnthropicProvider(
            settings.anthropic_api_key, settings.ai_model, settings.anthropic_base_url
        )
    if settings.ai_provider == AI_OLLAMA and settings.ollama_base_url:
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
    return None
