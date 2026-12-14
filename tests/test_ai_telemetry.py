"""Structured outputs and telemetry: every AI action says which model wrote
it, how long it took, what it used and roughly what it cost.

No network: Claude is a fake client (messages.create / beta.messages.create)
or the real SDK over an httpx2 mock transport; Ollama is an httpx mock
transport. The wall clock skills time a run with is pinned.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import anthropic
import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from billhound.ai import pricing, prompts, schemas, skills
from billhound.ai.provider import FALLBACK_BETA, AIError, AnthropicProvider, OllamaProvider
from billhound.api import create_app
from billhound.config import load_settings
from billhound.core.models import (
    AITelemetry,
    Brief,
    ClientStats,
    ExtractResult,
    Invoice,
    InvoiceDraftInput,
    ReminderDraft,
    fmt_cost,
    fmt_seconds,
)
from billhound.core.store import Store

MODEL = "claude-sonnet-5-5"
TODAY = date(2026, 11, 4)
_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

EXTRACT_REPLY = {
    "client_name": "Acme Studios", "client_email": "billing@acmestudios.test", "currency": "USD",
    "items": [{"name": "Logo design", "quantity": "1", "unit_amount": "800.00"}],
    "due_days": 14, "due_date": None, "note": "", "confidence": 0.95,
    "missing_fields": [], "warnings": [],
}
REMINDER_REPLY = {
    "subject": "Invoice 1006: a quick nudge",
    "note": "Hi Acme Studios, invoice 1006 for $800.00 is open. You can pay here: {PAY_LINK}. Thanks!",
    "rationale": "Gentle stage, first nudge.",
}
STATS = {"outstanding": "800.00", "overdue_count": 1, "overdue_amount": "800.00"}
BRIEF_REPLY = {
    "headline": "You're owed $800.00",
    "brief_markdown": "## Where you stand\nOpen invoices total $800.00; 1 is overdue.",
    "actions": ["Open the chase queue"],
}


# ------------------------------------------------------------- the fakes --
def _usage(input_tokens, output_tokens, iterations=None):
    return SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens, iterations=iterations)


def _reply(payload, *, usage=(700, 260), model=MODEL, stop_reason="end_turn"):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking="", signature="s"), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason, stop_details=None, model=model,
        usage=_usage(*usage) if isinstance(usage, tuple) else usage,
    )


def _status_error(cls, status, error_type):
    body = {"type": "error", "error": {"type": error_type, "message": "server detail"}}
    return cls(f"Error code: {status}", response=httpx2.Response(status, request=_REQUEST, json=body), body=body)


class FakeClaude:
    """messages.create and beta.messages.create answer from one script."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        endpoint = SimpleNamespace(create=self._create)
        self.messages = endpoint
        self.beta = SimpleNamespace(messages=endpoint)

    def _create(self, **request):
        self.calls.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _claude(*outcomes, model=MODEL, base_url="https://api.anthropic.com"):
    fake = FakeClaude(*outcomes)
    return AnthropicProvider("sk-test", model, base_url, client=fake), fake


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Each skill run takes exactly 1.2 s of wall clock."""
    ticks = {"t": 100.0}

    def tick():  # read twice per run, at its start and at its end
        ticks["t"] += 1.2
        return ticks["t"]

    monkeypatch.setattr(skills, "_clock", tick)
    return ticks


def _invoice(**kw) -> Invoice:
    base = dict(
        id="MOCK-1006", number="1006", status="SENT", client_name="Acme Studios",
        client_email="billing@acmestudios.test", currency="USD", total="800.00", due_amount="800.00",
        issue_date=date(2026, 10, 10), due_date=date(2026, 10, 25),
    )
    base.update(kw)
    return Invoice(**base)


def _remind(provider, **kw):
    return skills.draft_reminder(
        provider, invoice=_invoice(**kw), stage="gentle", tone="neutral",
        client_stats=None, prior_reminders=0, today=TODAY,
    )


def _brief(provider):
    return skills.weekly_brief(provider, stats=STATS, clients=[ClientStats(name="Acme Studios", email="a@acme.test")])


# --------------------------------------------------------------- schemas --
_ALLOWED_KEYS = {
    "type", "properties", "required", "additionalProperties", "items", "anyOf", "allOf",
    "$ref", "$defs", "enum", "const", "description", "title", "format", "minItems",
}
_FORMATS = {"date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"}


def _nodes(schema):
    yield schema
    for value in schema.values():
        if isinstance(value, dict):
            if "type" in value or "anyOf" in value or "$ref" in value:
                yield from _nodes(value)
            else:  # properties / $defs: a map of name -> schema
                for sub in value.values():
                    if isinstance(sub, dict):
                        yield from _nodes(sub)
        elif isinstance(value, list):
            for sub in value:
                if isinstance(sub, dict):
                    yield from _nodes(sub)


@pytest.mark.parametrize("schema", schemas.ALL, ids=lambda s: s.name)
def test_every_schema_is_one_the_api_accepts(schema):
    assert schema.format["type"] == "json_schema" and schema.format["schema"] is schema.schema
    for node in _nodes(schema.schema):
        assert set(node) <= _ALLOWED_KEYS, set(node) - _ALLOWED_KEYS
        if node.get("type") == "object":
            # additionalProperties false everywhere, and every key required:
            # the reply never omits one, and keeps the documented order.
            assert node["additionalProperties"] is False
            assert node["required"] == list(node["properties"])
        if "format" in node:
            assert node["format"] in _FORMATS
        assert node.get("minItems", 0) in (0, 1)


def test_constraints_the_api_rejects_ride_along_in_descriptions():
    props = schemas.EXTRACT.schema["properties"]
    assert "minimum: 0" in props["confidence"]["description"] and "maximum: 1" in props["confidence"]["description"]
    # Net terms carry the bound the invoice itself takes (InvoiceDraftInput.term_days).
    bound = {type(m).__name__: m for m in InvoiceDraftInput.model_fields["term_days"].metadata}
    integer = next(v for v in props["due_days"]["anyOf"] if v.get("type") == "integer")
    assert f"maximum: {bound['Le'].le}" in integer["description"] and f"minimum: {bound['Ge'].ge}" in integer["description"]
    assert "maxLength: 80" in schemas.REMINDER.schema["properties"]["subject"]["description"]
    brief = schemas.BRIEF.schema["properties"]
    assert "maxItems: 3" in brief["actions"]["description"] and "maxLength: 90" in brief["headline"]["description"]
    assert props["due_date"]["anyOf"][0] == {"type": "string", "format": "date"}


def test_schemas_are_the_replies_the_skills_read():
    app_side = {"source", "ignored_instructions", "telemetry", "screen"}
    assert list(schemas.EXTRACT.schema["properties"]) == [f for f in ExtractResult.model_fields if f not in app_side]
    assert list(schemas.REMINDER.schema["properties"]) == ["subject", "note", "rationale"]
    assert list(schemas.BRIEF.schema["properties"]) == ["headline", "brief_markdown", "actions"]
    assert {"subject", "note", "rationale"} <= set(ReminderDraft.model_fields)
    assert {"headline", "brief_markdown", "actions"} <= set(Brief.model_fields)
    item = schemas.EXTRACT.schema["$defs"]["LineItem"]
    assert list(item["properties"]) == ["name", "quantity", "unit_amount"]
    # A reply shaped by the schema validates as the domain model.
    assert ExtractResult.model_validate(schemas.EXTRACT.reply_model(**EXTRACT_REPLY).model_dump(mode="json"))
    assert schemas.BRIEF.reply_model(**BRIEF_REPLY)


def test_schemas_are_built_once_at_startup(monkeypatch):
    def rebuilt(*_a, **_k):
        raise AssertionError("schemas must not be rebuilt per request")

    monkeypatch.setattr(schemas, "transform_schema", rebuilt)
    p, fake = _claude(_reply(EXTRACT_REPLY), _reply(EXTRACT_REPLY))
    skills.extract_invoice(p, "Invoice Acme Studios $800 for logo design", today=TODAY)
    skills.extract_invoice(p, "Invoice Acme Studios $800 for logo design", today=TODAY)
    first, second = (c["output_config"]["format"] for c in fake.calls)
    assert first is second is schemas.EXTRACT.format  # the same pre-built object, byte-identical


# --------------------------------------------------------- request shape --
@pytest.mark.parametrize(
    "run, schema",
    [
        (lambda p: skills.extract_invoice(p, "Invoice Acme Studios $800, net 14", today=TODAY), schemas.EXTRACT),
        (_remind, schemas.REMINDER),
        (_brief, schemas.BRIEF),
    ],
    ids=["extract", "reminder", "brief"],
)
def test_extract_reminder_and_brief_ask_for_structured_outputs(run, schema):
    reply = {"extract": EXTRACT_REPLY, "reminder": REMINDER_REPLY, "brief": BRIEF_REPLY}[schema.name]
    p, fake = _claude(_reply(reply))
    result = run(p)
    (req,) = fake.calls
    assert req["output_config"] == {"effort": "low", "format": schema.format}
    assert not {"temperature", "top_p", "top_k"} & req.keys()
    assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
    assert result.source == "ai" and result.telemetry.schema_enforced is True
    assert p.structured_outputs is True


def test_the_command_router_sends_no_schema():
    p, fake = _claude(_reply({"intent": "question", "reply": "Billhound chases invoices."}))
    routed = skills.route_command(p, "zzz what is this zzz")
    assert fake.calls[0]["output_config"] == {"effort": "low"}
    assert routed["telemetry"]["skill"] == "route" and routed["telemetry"]["schema_enforced"] is False


def test_a_custom_base_url_and_an_effortless_model_still_get_the_schema():
    p, fake = _claude(_reply(REMINDER_REPLY), base_url="http://127.0.0.1:8099")
    _remind(p)
    assert fake.calls[0]["output_config"] == {"effort": "low", "format": schemas.REMINDER.format}
    assert "betas" not in fake.calls[0]
    p, fake = _claude(_reply(REMINDER_REPLY), model="claude-haiku-4-5")
    _remind(p)
    assert fake.calls[0]["output_config"] == {"format": schemas.REMINDER.format}


def test_the_real_sdk_sends_output_config_format():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": MODEL,
            "content": [{"type": "text", "text": json.dumps(EXTRACT_REPLY)}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 700, "output_tokens": 260},
        })

    client = anthropic.Anthropic(
        api_key="sk-test", base_url="https://api.anthropic.com", timeout=5.0, max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    p = AnthropicProvider("sk-test", MODEL, client=client)
    result = skills.extract_invoice(p, "Invoice Acme Studios $800 for logo design", today=TODAY)
    (req,) = seen
    body = json.loads(req.content)
    assert req.headers["anthropic-beta"] == FALLBACK_BETA
    assert body["output_config"] == {"effort": "low", "format": json.loads(json.dumps(schemas.EXTRACT.format))}
    t = result.telemetry
    assert (t.source, t.model, t.input_tokens, t.output_tokens, t.cost_usd) == ("ai", MODEL, 700, 260, "0.004")


# ---------------------------------------------- a model that refuses them --
def test_a_400_to_a_schema_is_retried_once_without_it_and_remembered(caplog):
    bad = _status_error(anthropic.BadRequestError, 400, "invalid_request_error")
    p, fake = _claude(bad, _reply(EXTRACT_REPLY), _reply(EXTRACT_REPLY))
    with caplog.at_level(logging.WARNING, logger="billhound.ai"):
        first = skills.extract_invoice(p, "Invoice Acme Studios $800 for logo design", today=TODAY)
    assert [("format" in c.get("output_config", {})) for c in fake.calls] == [True, False]
    assert fake.calls[1]["output_config"] == {"effort": "low"}
    assert first.source == "ai" and first.telemetry.schema_enforced is False
    assert p.structured_outputs is False and p.health()["ok"] is True
    (warning,) = [r for r in caplog.records if r.name == "billhound.ai"]
    assert "structured outputs" in warning.getMessage()
    skills.extract_invoice(p, "Invoice Acme Studios $800 for logo design", today=TODAY)
    assert "format" not in fake.calls[2]["output_config"]  # no more schemas, no more 400s


def test_a_400_that_is_not_about_the_schema_still_fails():
    bad = lambda: _status_error(anthropic.BadRequestError, 400, "invalid_request_error")  # noqa: E731
    p, fake = _claude(bad(), bad(), _reply(REMINDER_REPLY))
    draft = _remind(p)
    assert len(fake.calls) == 2 and draft.source == "fallback"
    t = draft.telemetry
    assert (t.fallback_reason, t.error, t.attempts, t.cost_usd) == ("ai_error", "HTTP 400", 1, "0")
    assert p.structured_outputs is None  # still unknown: the next draft tries the schema again
    _remind(p)
    assert "format" in fake.calls[2]["output_config"]


# ------------------------------------------------------ telemetry capture --
def test_an_ai_extraction_records_model_time_tokens_and_cost():
    p, _ = _claude(_reply(EXTRACT_REPLY, usage=(700, 260)))
    t = skills.extract_invoice(p, "Invoice Acme Studios $800 for logo design", today=TODAY).telemetry
    assert t.model_dump(exclude={"details"}) == {
        "skill": "extract", "source": "ai", "provider": "anthropic", "model": MODEL, "attempts": 1,
        "latency_ms": 1200, "input_tokens": 700, "output_tokens": 260, "stop_reason": "end_turn",
        "cost_usd": "0.004", "prices_as_of": "2026-10-06", "schema_enforced": True,
        "fallback_reason": None, "error": None,
        "label": "AI · claude-sonnet-5-5 · 1.2 s · $0.004", "cost_label": "$0.004",
    }
    assert t.details == [
        "Extracted by Claude (claude-sonnet-5-5)",
        "1 call · 1.2 s wall clock",
        "700 input + 260 output tokens · stop reason end_turn",
        "≈ $0.004 at list prices as of 2026-10-06: an estimate, not your bill",
        "Schema-enforced: the API held the reply to Billhound's JSON schema (structured outputs)",
    ]


def test_a_retry_is_counted_and_billed_too():
    cut_off = _reply('{"subject": "Invoice', usage=(300, 2048), stop_reason="max_tokens")
    p, fake = _claude(cut_off, _reply(REMINDER_REPLY, usage=(300, 400)))
    t = _remind(p).telemetry
    assert [c["max_tokens"] for c in fake.calls] == [2048, 4096]
    assert (t.source, t.attempts, t.input_tokens, t.output_tokens, t.stop_reason) == ("ai", 2, 600, 2448, "end_turn")
    # (600 x $2 + 2448 x $10) / 1M tokens, exactly
    assert Decimal(t.cost_usd) == Decimal("0.02568")
    assert t.label == "AI · claude-sonnet-5-5 · 1.2 s · $0.026"
    assert t.details[1] == "2 calls · 1.2 s wall clock"


def test_a_failed_call_falls_back_and_says_why():
    p, _ = _claude(_status_error(anthropic.AuthenticationError, 401, "authentication_error"))
    t = _remind(p).telemetry
    assert (t.source, t.label, t.fallback_reason, t.error) == ("fallback", "Template · deterministic", "ai_error", "HTTP 401")
    assert (t.attempts, t.cost_usd, t.input_tokens, t.schema_enforced) == (1, "0", None, False)
    assert t.details == [
        "Written by Billhound's deterministic template",
        "The AI call failed (HTTP 401)",
        "Claude was asked first: 1 call · 1.2 s wall clock, ≈ $0",
    ]


def test_a_draft_that_fails_the_checks_still_reports_what_it_cost():
    fee = {**REMINDER_REPLY, "note": REMINDER_REPLY["note"] + " A late fee applies after Friday."}
    p, _ = _claude(_reply(fee))
    t = _remind(p).telemetry
    assert (t.source, t.label, t.fallback_reason, t.cost_usd) == ("fallback", "Template · deterministic", "lint", "0.004")
    assert t.details[-1] == "Claude was asked first: 1 call · 1.2 s wall clock, ≈ $0.004"
    assert t.schema_enforced is False  # the card shows the template's words, not the schema'd reply


def test_a_brief_with_an_invented_figure_falls_back_with_figures_as_the_reason():
    p, _ = _claude(_reply({**BRIEF_REPLY, "headline": "You're owed $9,999.00"}))
    t = _brief(p).telemetry
    assert (t.source, t.label, t.fallback_reason) == ("fallback", "Template · deterministic", "figures")


def test_without_an_ai_every_skill_is_labelled_deterministic():
    extract = skills.extract_invoice(None, "Invoice Acme Studios $800 for logo design, net 14", today=TODAY)
    reminder, brief = _remind(None), _brief(None)
    assert extract.telemetry.label == "Parser · deterministic"
    assert reminder.telemetry.label == brief.telemetry.label == "Template · deterministic"
    for t in (extract.telemetry, reminder.telemetry, brief.telemetry):
        assert (t.source, t.provider, t.attempts, t.cost_usd, t.fallback_reason) == ("fallback", None, 0, None, "no_ai")
        assert t.details[1] == "No AI is configured (no ANTHROPIC_API_KEY or OLLAMA_BASE_URL)"
    assert extract.telemetry.details[0] == "Read by Billhound's built-in parser (deterministic)"


def test_a_server_side_fallback_is_priced_per_hop_at_each_models_rate():
    hops = [
        SimpleNamespace(type="message", model=None, input_tokens=1000, output_tokens=0),
        SimpleNamespace(type="fallback_message", model="claude-opus-5", input_tokens=1000, output_tokens=100),
    ]
    served = _reply(REMINDER_REPLY, usage=_usage(1000, 100, iterations=hops), model="claude-opus-5")
    p, _ = _claude(served, model="claude-opus-5-5")
    t = _remind(p).telemetry
    assert (t.model, t.input_tokens, t.output_tokens) == ("claude-opus-5", 2000, 100)
    # 1000 x $4 (Opus 5.5, the declined hop) + 1000 x $5 + 100 x $25 (Opus 5, the serving hop)
    assert Decimal(t.cost_usd) == Decimal("0.0115")


def test_a_model_with_no_price_on_file_gets_no_cost():
    p, _ = _claude(_reply(REMINDER_REPLY, model="claude-future-9"), model="claude-future-9")
    t = _remind(p).telemetry
    assert (t.cost_usd, t.prices_as_of, t.label) == (None, None, "AI · claude-future-9 · 1.2 s")
    assert "No price on file for claude-future-9: cost not estimated" in t.details


def test_the_router_reports_telemetry_only_when_the_ai_was_asked():
    p, fake = _claude(_reply({"intent": "chase_overdue", "reply": "Opening the chase queue."}))
    assert "telemetry" not in skills.route_command(p, "Invoice Juniper $450 for icons, net 7")
    assert fake.calls == []  # the keyword router knew
    routed = skills.route_command(p, "zzz hmm zzz")
    assert routed["intent"] == "chase_overdue"
    assert routed["telemetry"]["label"] == "AI · claude-sonnet-5-5 · 1.2 s · $0.004"


def test_an_unusable_route_falls_back_to_the_keyword_router():
    p, _ = _claude(_reply({"intent": "launch_rockets", "reply": "Sure."}))
    routed = skills.route_command(p, "zzz hmm zzz")
    t = routed["telemetry"]
    assert routed["intent"] == "unknown"
    assert (t["label"], t["fallback_reason"], t["cost_usd"]) == ("Keyword router · deterministic", "invalid", "0.004")
    assert t["details"][0] == "Routed by Billhound's keyword router (deterministic)"


def test_a_provider_with_only_complete_still_gets_a_chip():
    class Bare:  # duck-typed: no generate(), no usage
        name, model = "anthropic", "test-model"

        def complete(self, system, user, *, max_tokens=1200):
            return json.dumps(REMINDER_REPLY)

    t = _remind(Bare()).telemetry
    assert (t.source, t.input_tokens, t.cost_usd, t.label) == ("ai", None, None, "AI · test-model · 1.2 s")


def test_ollama_reports_tokens_and_a_local_cost_and_sends_no_schema():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={
            "model": "qwen3:8b", "message": {"role": "assistant", "content": json.dumps(REMINDER_REPLY)},
            "done": True, "done_reason": "stop", "prompt_eval_count": 410, "eval_count": 95,
        })

    p = OllamaProvider("http://ollama.test:11434", "qwen3:8b", transport=httpx.MockTransport(handler))
    t = _remind(p).telemetry
    assert seen[0]["format"] == "json"  # unchanged: Ollama is never sent the schema
    assert (t.provider, t.model, t.input_tokens, t.output_tokens, t.stop_reason) == ("ollama", "qwen3:8b", 410, 95, "stop")
    assert (t.cost_usd, t.prices_as_of, t.schema_enforced) == ("0", None, False)
    assert t.label == "AI · qwen3:8b · 1.2 s · $0 (local)"
    assert "Local model: no per-token charge" in t.details


def test_a_refusal_is_billed_and_falls_back():
    refusal = _reply("", usage=(500, 0), stop_reason="refusal")
    refusal.stop_details = SimpleNamespace(category="cyber")
    p, fake = _claude(refusal)
    t = _remind(p).telemetry
    assert len(fake.calls) == 1  # refusals are not retried
    assert (t.fallback_reason, t.error, t.stop_reason, t.cost_usd) == ("ai_error", "declined", "refusal", "0.001")


# ------------------------------------------------------------- the money --
def test_the_price_table_is_dated_and_matches_the_list():
    assert pricing.PRICES_AS_OF == "2026-10-06"
    per_million = {m: (p.input, p.output) for m, p in pricing.PRICES.items()}
    assert per_million["claude-sonnet-5-5"] == (Decimal("2"), Decimal("10"))
    assert per_million["claude-haiku-5-5"] == (Decimal("0.10"), Decimal("0.50"))
    assert per_million["claude-opus-5-5"] == (Decimal("4"), Decimal("20"))


def test_cost_math_is_exact_decimal():
    million = 1_000_000
    assert pricing.estimate([("claude-sonnet-5-5", million, million)]) == Decimal("12")
    assert pricing.estimate([("claude-opus-5-5", 700, 260)]) == Decimal("0.008")
    one_token = pricing.estimate([("claude-haiku-5-5", 1, 0)])
    assert isinstance(one_token, Decimal) and one_token == Decimal("0.0000001")
    assert pricing.as_text(one_token) == "0.0000001"  # never "1E-7"
    assert pricing.as_text(Decimal("0.004000")) == "0.004" and pricing.as_text(Decimal(0)) == "0"
    # 0.1 + 0.2 in binary floating point is 0.30000000000000004; in Decimal it is 0.3.
    assert pricing.estimate([("claude-sonnet-5-5", 50_000, 0), ("claude-opus-5-5", 50_000, 0)]) == Decimal("0.3")


def test_haiku_bills_a_long_prompt_on_the_higher_card():
    assert pricing.estimate([("claude-haiku-5-5", 100_000, 0)]) == Decimal("0.01")
    assert pricing.estimate([("claude-haiku-5-5", 100_001, 1000)]) == Decimal("0.0500005") + Decimal("0.0025")


def test_an_unknown_model_makes_the_whole_estimate_unknown():
    assert pricing.estimate([("claude-future-9", 1, 1)]) is None
    assert pricing.estimate([("claude-sonnet-5-5", 10, 10), ("claude-future-9", 1, 1)]) is None


@pytest.mark.parametrize(
    "value, text",
    [("0", "$0"), ("0.00004", "<$0.0001"), ("0.00005", "$0.0001"), ("0.00012", "$0.0001"),
     ("0.000949", "$0.0009"), ("0.00095", "$0.001"), ("0.004", "$0.004"), ("0.004664", "$0.005"),
     ("0.0045", "$0.005"), ("0.994", "$0.994"), ("0.995", "$1.00"), ("12.345", "$12.35")],
)
def test_cost_labels(value, text):
    assert fmt_cost(Decimal(value)) == text


@pytest.mark.parametrize("ms, text", [(0, "<0.1 s"), (49, "<0.1 s"), (50, "0.1 s"), (1200, "1.2 s"), (1250, "1.3 s"), (12049, "12.0 s")])
def test_time_labels(ms, text):
    assert fmt_seconds(ms) == text


# ---------------------------------------------------------------- the API --
class _ClaudeStub:
    """Answers each skill the way a compliant model would, with usage."""

    def __init__(self):
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request):
        self.requests.append(request)
        system, user = request["system"], request["messages"][0]["content"]
        if system == prompts.EXTRACT_SYSTEM:
            reply = EXTRACT_REPLY
        elif system == prompts.REMINDER_SYSTEM:
            data = json.loads(user.split("\n", 1)[1])
            number, amount = data["invoice_number"], data["amount_due"].split()[0]
            reply = {"subject": f"Invoice {number}: a quick nudge",
                     "note": f"Hi, invoice {number} for ${amount} is open. You can pay here: {{PAY_LINK}}. Thanks!",
                     "rationale": "Matches the stage."}
        elif system == prompts.BRIEF_SYSTEM:
            stats = json.loads(user.split("\n", 1)[1])["stats"]
            reply = {"headline": f"You're owed ${stats['outstanding']}",
                     "brief_markdown": f"## Where you stand\nOpen invoices total ${stats['outstanding']}.",
                     "actions": ["Open the chase queue"]}
        else:
            reply = {"intent": "question", "reply": "Billhound drafts and chases invoices."}
        return _reply(reply, usage=(700, 260))


def _app(tmp_path, key=True):
    env = {"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")}
    if key:
        env["ANTHROPIC_API_KEY"] = "sk-ant-test"
    app = create_app(load_settings(env))
    stub = _ClaudeStub()
    if key:
        app.state.billhound.provider = AnthropicProvider("sk-ant-test", MODEL, client=stub)
    return app, stub


def test_the_api_serves_chip_data_and_keeps_it_with_each_draft(tmp_path):
    app, stub = _app(tmp_path)
    label = "AI · claude-sonnet-5-5 · 1.2 s · $0.004"
    with TestClient(app) as client:
        extract = client.post("/api/invoices/extract", json={
            "text": "Invoice Acme Studios $800 for logo design, net 14, billing@acmestudios.test"}).json()
        queue = client.get("/api/chase/queue").json()["queue"]
        again = client.get("/api/chase/queue").json()["queue"]
        brief = client.get("/api/brief", params={"force": "true"}).json()
        cached = client.get("/api/brief").json()
        command = client.post("/api/command", json={"text": "zzz unparseable zzz"}).json()
        activity = client.get("/api/activity").json()["events"]

    calls = len(stub.requests)
    assert calls == 3 + len(queue)  # the second queue load and the cached brief call nothing
    for t in [extract["telemetry"], brief["telemetry"], *(i["reminder"]["telemetry"] for i in queue)]:
        assert (t["label"], t["schema_enforced"], t["cost_usd"], t["latency_ms"]) == (label, True, "0.004", 1200)
        assert t["details"][0].endswith("by Claude (claude-sonnet-5-5)")
    # Stored with the draft: the reload reads the same run back from the database.
    assert [i["reminder"]["telemetry"] for i in again] == [i["reminder"]["telemetry"] for i in queue]
    assert cached["telemetry"] == brief["telemetry"]
    assert command["telemetry"]["label"] == label and command["telemetry"]["schema_enforced"] is False

    logged = {}
    for row in activity:
        logged.setdefault(row["kind"], row["payload"])
    for kind in ("extract", "reminder.drafted", "brief.generated", "command.routed"):
        ai = logged[kind]["ai"]
        assert ai["label"] == label and ai["model"] == MODEL and "details" not in ai, kind
        assert (ai["input_tokens"], ai["output_tokens"], ai["cost_usd"]) == (700, 260, "0.004")
    assert logged["brief.generated"]["source"] == "ai" and logged["command.routed"]["intent"] == "question"


def test_keyless_drafts_say_deterministic(tmp_path):
    app, _ = _app(tmp_path, key=False)
    with TestClient(app) as client:
        extract = client.post("/api/invoices/extract", json={"text": "Invoice Acme Studios $800 for logo, net 14"}).json()
        queue = client.get("/api/chase/queue").json()["queue"]
        brief = client.get("/api/brief").json()
        command = client.post("/api/command", json={"text": "zzz unparseable zzz"}).json()
        kinds = [r["kind"] for r in client.get("/api/activity").json()["events"]]
    assert extract["telemetry"]["label"] == "Parser · deterministic"
    assert {i["reminder"]["telemetry"]["label"] for i in queue} == {"Template · deterministic"}
    assert brief["telemetry"]["label"] == "Template · deterministic"
    assert "telemetry" not in command and "command.routed" not in kinds  # no AI was asked
    assert "brief.generated" in kinds


def test_reminders_from_before_telemetry_still_load(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:  # the reminders table as the previous release made it
        conn.execute(
            "CREATE TABLE reminders (id INTEGER PRIMARY KEY AUTOINCREMENT, invoice_id TEXT NOT NULL,"
            " invoice_number TEXT NOT NULL DEFAULT '', stage TEXT NOT NULL, tone TEXT NOT NULL,"
            " subject TEXT NOT NULL, note TEXT NOT NULL, rationale TEXT NOT NULL DEFAULT '',"
            " status TEXT NOT NULL DEFAULT 'pending', source TEXT NOT NULL DEFAULT 'fallback',"
            " created_at TEXT NOT NULL, sent_at TEXT)"
        )
        conn.execute(
            "INSERT INTO reminders(invoice_id,invoice_number,stage,tone,subject,note,created_at)"
            " VALUES('MOCK-1006','1006','gentle','neutral','Hi','Pay {PAY_LINK}','2026-11-01T10:00:00+00:00')"
        )
    store = Store(db)
    (old,) = store.reminders_for("MOCK-1006")
    assert old.telemetry is None
    t = AITelemetry(skill="reminder", source="ai", provider="anthropic", model=MODEL, attempts=1,
                    latency_ms=900, input_tokens=10, output_tokens=5, cost_usd="0.00007", schema_enforced=True)
    new = store.add_reminder(ReminderDraft(invoice_id="MOCK-1008", invoice_number="1008", stage="firm",
                                           tone="firm", subject="s", note="n", telemetry=t))
    assert store.get_reminder(new.id).telemetry == t
    raw = sqlite3.connect(db).execute("SELECT telemetry FROM reminders WHERE id=?", (new.id,)).fetchone()[0]
    assert "label" not in json.loads(raw)  # only the measurements are stored; the words are derived
    Store(db)  # a second open finds nothing to migrate


def test_a_reply_cut_off_twice_is_an_error_with_both_attempts_billed():
    cut = lambda: _reply('{"subject"', usage=(100, 2048), stop_reason="max_tokens")  # noqa: E731
    p, _ = _claude(cut(), cut())
    with pytest.raises(AIError):
        p.complete("s", "u")
    t = _remind(_claude(cut(), cut())[0]).telemetry
    assert (t.source, t.attempts, t.output_tokens, t.fallback_reason, t.error) == (
        "fallback", 2, 4096, "ai_error", "reply cut off")
