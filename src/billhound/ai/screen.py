"""A second model screens client text for prompt injection (defense in depth).

ai.injection's patterns catch the phrasings they list; a paraphrase, or a
language they don't know, gets through. With an Anthropic key set, this
screen also asks Claude Haiku 5.5 whether the text tries to instruct the
software, with structured outputs, so the reply is always
{"suspected_injection": bool, "reason": str}.

Warn-only: it removes nothing and changes no field. A suspicion raises the
review card's injection badge (ExtractResult.screen), so the freelancer
checks the draft before anything is sent. A refusal counts as suspected. A
failure (no connection, a bad key, an unusable reply) leaves the badge alone:
it is logged once, like every provider failure (status and error type, never
the text), and recorded on the verdict.

The request is a plain Messages call: Claude Haiku 5.5 has no server-side
refusal fallback, so there is no fallbacks parameter and no beta header; no
sampling parameters; effort low, with room in max_tokens for the thinking it
may still do. BILLHOUND_INJECTION_SCREEN=0 turns the screen off.
"""

from __future__ import annotations

import json
import logging
import time
from decimal import Decimal
from typing import Any, Optional

import anthropic
from pydantic import ValidationError

from ..config import Settings
from ..core.models import AITelemetry, ScreenVerdict
from . import pricing, prompts, schemas
from .provider import ANTHROPIC_API, TRUNCATED, AIError, _anthropic_error, _usage_parts, failure_words

log = logging.getLogger("billhound.ai")

SCREEN_MODEL = "claude-haiku-5-5"
#: Thinking counts toward max_tokens; the verdict itself is one sentence.
MAX_TOKENS = 1024
_REASON_MAX = 240

#: The wall clock a screen is timed with (tests may pin it).
_clock = time.perf_counter


class InjectionScreen:
    """Claude Haiku 5.5 as a warn-only second opinion on client text."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str = "",
        base_url: str = ANTHROPIC_API,
        *,
        model: str = SCREEN_MODEL,
        client: Any = None,
    ) -> None:
        self.model = model
        # `client` lets tests pass a fake exposing messages.create; building
        # the real one makes no network call.
        self._client = client if client is not None else anthropic.Anthropic(
            api_key=api_key, base_url=base_url.rstrip("/"), timeout=15.0, max_retries=1
        )

    def check(self, text: str) -> ScreenVerdict:
        """The verdict on ``text``. Never raises: a failure is a verdict too."""
        system, user = prompts.build_screen_prompt(text)
        started = _clock()
        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "low", "format": schemas.SCREEN.format},
            )
        except anthropic.AnthropicError as exc:
            return self._failed(_anthropic_error(exc), started)
        try:
            stop_reason = message.stop_reason
            # Read blocks by type: a reply can open with an empty thinking block.
            reply = "".join(b.text for b in (message.content or []) if b.type == "text").strip()
        except (AttributeError, TypeError):
            return self._failed(AIError("unexpected response", kind="bad_response", retryable=False), started)
        served = str(getattr(message, "model", None) or self.model)
        parts = _usage_parts(getattr(message, "usage", None), self.model, served)

        if stop_reason == "refusal":
            category = getattr(getattr(message, "stop_details", None), "category", None) or "uncategorized"
            return ScreenVerdict(
                model=served, suspected=True, refused=True,
                reason=f"The screening model declined to read this text ({category}); that counts as suspected.",
                telemetry=self._telemetry(started, served, parts, stop_reason),
            )
        if stop_reason == TRUNCATED:
            err = AIError("reply cut off at max_tokens", kind=TRUNCATED)
            return self._failed(err, started, served=served, parts=parts, stop_reason=stop_reason)
        try:
            verdict = schemas.SCREEN.reply_model.model_validate(json.loads(reply))
        except (ValueError, ValidationError):  # json.JSONDecodeError included
            err = AIError("unexpected reply", kind="bad_response", retryable=False)
            return self._failed(err, started, served=served, parts=parts, stop_reason=stop_reason)
        return ScreenVerdict(
            model=served,
            suspected=verdict.suspected_injection,
            reason=_short(verdict.reason),
            telemetry=self._telemetry(started, served, parts, stop_reason),
        )

    # ------------------------------------------------------------ helpers --
    def _telemetry(
        self,
        started: float,
        served: str,
        parts: list[tuple[str, int, int]],
        stop_reason: Optional[str],
        *,
        error: Optional[AIError] = None,
    ) -> AITelemetry:
        # No reply came back: nothing was billed. A reply without usage: unknown.
        cost: Optional[Decimal] = pricing.estimate(parts) if parts else (Decimal(0) if stop_reason is None else None)
        return AITelemetry(
            skill="screen",
            source="fallback" if error is not None else "ai",
            provider=self.name,
            model=served,
            attempts=1,
            latency_ms=round((_clock() - started) * 1000),
            input_tokens=sum(p[1] for p in parts) if parts else None,
            output_tokens=sum(p[2] for p in parts) if parts else None,
            stop_reason=stop_reason,
            cost_usd=pricing.as_text(cost) if cost is not None else None,
            prices_as_of=pricing.PRICES_AS_OF if cost is not None else None,
            schema_enforced=error is None,
            fallback_reason="ai_error" if error is not None else None,
            error=failure_words(error) if error is not None else None,
        )

    def _failed(
        self,
        err: AIError,
        started: float,
        *,
        served: Optional[str] = None,
        parts: Optional[list[tuple[str, int, int]]] = None,
        stop_reason: Optional[str] = None,
    ) -> ScreenVerdict:
        status = f"HTTP {err.status}" if err.status is not None else "no HTTP status"
        log.warning("billhound: injection screen (%s) failed: %s, %s", self.model, err.kind, status)
        served = served or self.model
        return ScreenVerdict(
            model=served,
            error=failure_words(err),
            telemetry=self._telemetry(started, served, parts or [], stop_reason, error=err),
        )


def _short(reason: str) -> str:
    reason = " ".join(str(reason).split())
    return reason if len(reason) <= _REASON_MAX else reason[: _REASON_MAX - 1].rstrip() + "…"


def pick_screen(settings: Settings) -> Optional[InjectionScreen]:
    """The screen, when an Anthropic key is set and it isn't switched off."""
    if not settings.anthropic_api_key or not settings.injection_screen:
        return None
    return InjectionScreen(settings.anthropic_api_key, settings.anthropic_base_url)
