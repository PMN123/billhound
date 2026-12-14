"""LLM providers: Claude through the official SDK, Ollama over httpx, and how
a key or URL in the environment (or .env) selects them.

No network: the SDK gets a fake client, or its real client over an httpx2
mock transport; Ollama gets an httpx mock transport.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from types import SimpleNamespace

import anthropic
import httpx
import httpx2
import pytest

from billhound.ai import prompts, schemas, skills
from billhound.ai.provider import (
    FALLBACK_BETA,
    FALLBACK_MODELS,
    MIN_MAX_TOKENS,
    AIError,
    AnthropicProvider,
    OllamaProvider,
    pick_provider,
)
from billhound.ai.screen import SCREEN_MODEL
from billhound.config import load_dotenv, load_settings

SYSTEM = "You are a test."
SECRET = "client text 7f3a: never log this"
MODEL = "claude-sonnet-5-5"


# ------------------------------------------------------------ SDK fakes --
def _text(t):
    return SimpleNamespace(type="text", text=t)


def _message(*blocks, stop_reason="end_turn", stop_details=None):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, stop_details=stop_details)


class _Endpoint:
    def __init__(self, outcomes, calls):
        self._outcomes = outcomes
        self._calls = calls

    def create(self, **kwargs):
        self._calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeClaude:
    """Stands in for anthropic.Anthropic: messages.create and beta.messages.create."""

    def __init__(self, *outcomes):
        outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.beta_calls: list[dict] = []
        self.messages = _Endpoint(outcomes, self.calls)
        self.beta = SimpleNamespace(messages=_Endpoint(outcomes, self.beta_calls))


_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls, status, error_type):
    body = {"type": "error", "error": {"type": error_type, "message": "server detail, not for logs"}}
    return cls(f"Error code: {status}", response=httpx2.Response(status, request=_REQUEST, json=body), body=body)


def _claude(*outcomes, model=MODEL, base_url="https://api.anthropic.com"):
    fake = FakeClaude(*outcomes)
    return AnthropicProvider("sk-test", model, base_url, client=fake), fake


# ------------------------------------------------------- request shape --
def test_claude_request_has_no_sampling_params_and_low_effort():
    p, fake = _claude(_message(_text('{"ok": true}')))
    assert p.complete(SYSTEM, "hi", max_tokens=700) == '{"ok": true}'
    (req,) = fake.beta_calls
    assert fake.calls == []
    # claude-sonnet-5-5 answers a non-default temperature with HTTP 400.
    assert not {"temperature", "top_p", "top_k", "thinking"} & req.keys()
    assert req["output_config"] == {"effort": "low"}
    assert req["max_tokens"] == MIN_MAX_TOKENS >= 2048  # thinking counts toward it
    assert req["model"] == MODEL
    assert req["system"] == SYSTEM
    assert req["messages"] == [{"role": "user", "content": "hi"}]
    # The Claude API gets the server-side refusal fallback.
    assert req["betas"] == [FALLBACK_BETA] == ["server-side-fallback-2026-07-01"]
    assert req["fallbacks"] == "default"


def test_custom_base_url_gets_a_plain_messages_request():
    p, fake = _claude(_message(_text("{}")), base_url="http://127.0.0.1:8099/")
    p.complete(SYSTEM, "hi", max_tokens=4096)
    (req,) = fake.calls
    assert fake.beta_calls == []
    assert "betas" not in req and "fallbacks" not in req
    assert req["max_tokens"] == 4096  # above the floor, the skill's budget stands
    assert req["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-sonnet-4-5"])
def test_models_without_effort_support_get_no_output_config(model):
    p, fake = _claude(_message(_text("{}")), model=model)
    p.complete(SYSTEM, "hi")
    assert "output_config" not in fake.calls[0]


# ------------------------------------------ the server-side fallback gate --
def test_the_fallback_models_are_the_documented_ones():
    # The models Anthropic documents fallbacks="default" for on the Claude API.
    assert FALLBACK_MODELS == {
        "claude-fable-5-1", "claude-mythos-5-1", "claude-fable-5",
        "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
    }
    assert MODEL in FALLBACK_MODELS  # the default drafting model keeps it
    assert SCREEN_MODEL not in FALLBACK_MODELS  # Claude Haiku 5.5 has no server-side fallback


@pytest.mark.parametrize("model", sorted(FALLBACK_MODELS))
def test_a_documented_model_on_the_claude_api_asks_for_the_fallback(model):
    p, fake = _claude(_message(_text("{}")), model=model)
    p.complete(SYSTEM, "hi")
    (req,) = fake.beta_calls
    assert fake.calls == []
    assert (req["model"], req["betas"], req["fallbacks"]) == (model, [FALLBACK_BETA], "default")


@pytest.mark.parametrize(
    "model",
    ["claude-haiku-5-5", "claude-haiku-4-5", "claude-sonnet-5", "claude-sonnet-4-6", "claude-opus-4-8",
     "claude-mythos-5"],
)
def test_any_other_model_gets_a_plain_messages_request(model):
    # On the Claude API too: with fallbacks="default" a declined Claude Haiku
    # 5.5 request stays declined, and an undocumented model may refuse the beta.
    p, fake = _claude(_message(_text("{}")), model=model)
    assert p.complete(SYSTEM, "hi") == "{}"
    (req,) = fake.calls
    assert fake.beta_calls == []
    assert req["model"] == model
    assert "betas" not in req and "fallbacks" not in req


def test_reply_text_is_read_by_block_type():
    p, _ = _claude(
        _message(
            SimpleNamespace(type="thinking", thinking="", signature="sig"),
            SimpleNamespace(type="fallback"),
            _text('{"a": '),
            _text("1}"),
        )
    )
    assert p.complete(SYSTEM, "hi") == '{"a": 1}'


# ------------------------------------------------------- stop reasons --
def test_cut_off_reply_is_a_retryable_truncation():
    p, _ = _claude(_message(_text('{"subject": "Hi'), stop_reason="max_tokens"))
    with pytest.raises(AIError) as info:
        p.complete(SYSTEM, "hi")
    assert info.value.truncated and info.value.retryable


def test_refusal_is_not_retried():
    p, _ = _claude(_message(stop_reason="refusal", stop_details=SimpleNamespace(category="cyber")))
    with pytest.raises(AIError) as info:
        p.complete(SYSTEM, "hi")
    assert info.value.kind == "refusal" and not info.value.retryable
    assert "cyber" in str(info.value)


@pytest.mark.parametrize("message", [_message(), _message(_text("   ")), SimpleNamespace(content=None, stop_reason="end_turn")])
def test_empty_reply_is_an_error(message):
    p, _ = _claude(message)
    with pytest.raises(AIError):
        p.complete(SYSTEM, "hi")


def test_unexpected_response_object_is_a_permanent_error():
    # e.g. a proxy behind ANTHROPIC_BASE_URL answering 200 with an HTML page
    p, _ = _claude("<html>proxy login</html>")
    with pytest.raises(AIError) as info:
        p.complete(SYSTEM, "hi")
    assert info.value.kind == "bad_response" and not info.value.retryable


# ------------------------------------------------------- SDK exceptions --
@pytest.mark.parametrize(
    "exc, status, retryable",
    [
        (_status_error(anthropic.BadRequestError, 400, "invalid_request_error"), 400, False),
        (_status_error(anthropic.AuthenticationError, 401, "authentication_error"), 401, False),
        (_status_error(anthropic.PermissionDeniedError, 403, "permission_error"), 403, False),
        (_status_error(anthropic.NotFoundError, 404, "not_found_error"), 404, False),
        (_status_error(anthropic.UnprocessableEntityError, 422, "invalid_request_error"), 422, False),
        (_status_error(anthropic.RateLimitError, 429, "rate_limit_error"), 429, True),
        (_status_error(anthropic.InternalServerError, 500, "api_error"), 500, True),
        (_status_error(anthropic.OverloadedError, 529, "overloaded_error"), 529, True),
        (anthropic.APIConnectionError(request=_REQUEST), None, True),
        (anthropic.APITimeoutError(request=_REQUEST), None, True),
        (anthropic.AnthropicError("client-side problem"), None, False),
    ],
)
def test_sdk_errors_map_to_retryable_or_permanent(exc, status, retryable):
    p, _ = _claude(exc)
    with pytest.raises(AIError) as info:
        p.complete(SYSTEM, "hi")
    assert info.value.status == status
    assert info.value.retryable is retryable


def test_permanent_claude_error_costs_exactly_one_call():
    p, fake = _claude(
        _status_error(anthropic.AuthenticationError, 401, "authentication_error"),
        _message(_text('{"intent": "question"}')),
    )
    assert skills._call_json(p, SYSTEM, "hi") is None
    assert len(fake.beta_calls) == 1


@pytest.mark.parametrize(
    "exc",
    [
        _status_error(anthropic.RateLimitError, 429, "rate_limit_error"),
        _status_error(anthropic.InternalServerError, 500, "api_error"),
        anthropic.APIConnectionError(request=_REQUEST),
    ],
)
def test_transient_claude_error_gets_the_one_retry(exc):
    p, fake = _claude(exc, _message(_text('{"intent": "question"}')))
    assert skills._call_json(p, SYSTEM, "hi") == {"intent": "question"}
    assert len(fake.beta_calls) == 2


def test_cut_off_claude_reply_is_retried_with_a_bigger_budget():
    p, fake = _claude(
        _message(_text('{"a"'), stop_reason="max_tokens"),
        _message(_text('{"a": 1}')),
    )
    assert skills._call_json(p, SYSTEM, "hi") == {"a": 1}
    assert [c["max_tokens"] for c in fake.beta_calls] == [2048, 4096]


# ------------------------------------------------- logging and health --
def test_failure_is_logged_once_without_prompt_text_and_recorded(caplog):
    p, _ = _claude(_status_error(anthropic.BadRequestError, 400, "invalid_request_error"))
    assert p.health() == {"ok": None, "last_ok_at": None, "last_error": None}
    with caplog.at_level(logging.WARNING, logger="billhound.ai"), pytest.raises(AIError):
        p.complete(SECRET, SECRET)
    (record,) = [r for r in caplog.records if r.name == "billhound.ai"]
    assert record.levelno == logging.WARNING
    line = record.getMessage()
    assert "HTTP 400" in line and "invalid_request_error" in line
    assert SECRET not in line and "server detail" not in line

    health = p.health()
    assert health["ok"] is False
    err = health["last_error"]
    assert (err["status"], err["kind"], err["retryable"]) == (400, "invalid_request_error", False)
    assert datetime.fromisoformat(err["at"]).tzinfo is not None
    assert SECRET not in json.dumps(health) and "server detail" not in json.dumps(health)


def test_a_later_success_marks_the_provider_healthy_again():
    p, _ = _claude(_status_error(anthropic.RateLimitError, 429, "rate_limit_error"), _message(_text("{}")))
    with pytest.raises(AIError):
        p.complete(SYSTEM, "hi")
    p.complete(SYSTEM, "hi")
    health = p.health()
    assert health["ok"] is True and health["last_ok_at"]
    assert health["last_error"]["status"] == 429  # still there for the status page


# ------------------------------------- the real SDK over a mock transport --
def _ok_body(text):
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": MODEL,
        "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": text}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 5},
    }


def _sdk_provider(handler, base_url="https://api.anthropic.com", model=MODEL):
    client = anthropic.Anthropic(
        api_key="sk-test", base_url=base_url, timeout=5.0, max_retries=1,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicProvider("sk-test", model, base_url, client=client)


def test_real_sdk_sends_the_documented_request():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json=_ok_body('{"ok": true}'))

    assert _sdk_provider(handler).complete(SYSTEM, "hi", max_tokens=200) == '{"ok": true}'
    (req,) = seen
    body = json.loads(req.content)
    assert req.url.path == "/v1/messages"
    assert req.headers["anthropic-beta"] == FALLBACK_BETA
    assert body["fallbacks"] == "default"
    assert body["output_config"] == {"effort": "low"}
    assert body["max_tokens"] == 2048
    assert body["system"] == SYSTEM
    assert not {"temperature", "top_p", "top_k", "thinking"} & body.keys()


def test_real_sdk_sends_claude_haiku_5_5_without_the_fallback():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json={**_ok_body('{"ok": true}'), "model": "claude-haiku-5-5"})

    p = _sdk_provider(handler, model="claude-haiku-5-5")
    assert p.complete(SYSTEM, "hi") == '{"ok": true}'
    (req,) = seen
    body = json.loads(req.content)
    assert str(req.url) == "https://api.anthropic.com/v1/messages"  # the plain endpoint, no ?beta=true
    assert "anthropic-beta" not in req.headers
    assert body["model"] == "claude-haiku-5-5" and "fallbacks" not in body
    assert body["output_config"] == {"effort": "low"}


def test_real_sdk_custom_base_url_has_no_fallback_beta():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json=_ok_body("{}"))

    _sdk_provider(handler, base_url="http://127.0.0.1:8099").complete(SYSTEM, "hi")
    (req,) = seen
    assert str(req.url) == "http://127.0.0.1:8099/v1/messages"
    assert "anthropic-beta" not in req.headers
    assert "fallbacks" not in json.loads(req.content)


def test_real_sdk_retries_overload_once_and_a_bad_key_never():
    seen = []

    def bad_key(request):
        seen.append(request)
        return httpx2.Response(
            401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
        )

    with pytest.raises(AIError) as info:
        _sdk_provider(bad_key).complete(SYSTEM, "hi")
    assert (info.value.status, info.value.retryable, len(seen)) == (401, False, 1)

    seen.clear()

    def overloaded(request):
        seen.append(request)
        return httpx2.Response(
            529, headers={"retry-after-ms": "1"},
            json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        )

    with pytest.raises(AIError) as info:
        _sdk_provider(overloaded).complete(SYSTEM, "hi")
    assert (info.value.status, info.value.retryable, len(seen)) == (529, True, 2)  # max_retries=1


def test_default_client_is_one_sdk_client_per_provider():
    p = AnthropicProvider("sk-test", MODEL)
    client = p._client
    assert isinstance(client, anthropic.Anthropic)
    assert str(client.base_url).rstrip("/") == "https://api.anthropic.com"
    assert (client.timeout, client.max_retries) == (45.0, 1)


# --------------------------------------------------------------- Ollama --
def _ollama(handler):
    return OllamaProvider("http://ollama.test:11434/", "qwen3:8b", transport=httpx.MockTransport(handler))


def test_ollama_request_constrains_json_and_turns_thinking_off():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": '{"ok": true}', "thinking": "hidden"},
            "done": True, "done_reason": "stop",
        })

    p = _ollama(handler)
    assert p.complete(SYSTEM, "hi", max_tokens=1024) == '{"ok": true}'
    (req,) = seen
    body = json.loads(req.content)
    assert str(req.url) == "http://ollama.test:11434/api/chat"
    assert body["format"] == "json" and body["think"] is False and body["stream"] is False
    assert body["options"] == {"temperature": 0.2, "num_predict": 1024}
    assert body["messages"] == [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    assert p.health()["ok"] is True


@pytest.mark.parametrize(
    "response, retryable, truncated",
    [
        (lambda: httpx.Response(404, json={"error": "model 'qwen3:8b' not found"}), False, False),
        (lambda: httpx.Response(400, json={"error": "invalid request"}), False, False),
        (lambda: httpx.Response(500, json={"error": "boom"}), True, False),
        (lambda: httpx.Response(200, json={"message": {"content": '{"a": '}, "done_reason": "length"}), True, True),
        (lambda: httpx.Response(200, json={"message": {"content": "  "}, "done_reason": "stop"}), True, False),
        (lambda: httpx.Response(200, json={"message": None}), True, False),
        (lambda: httpx.Response(200, text="<html>not json</html>"), False, False),
    ],
)
def test_ollama_failures_are_classified(response, retryable, truncated, caplog):
    p = _ollama(lambda request: response())
    with caplog.at_level(logging.WARNING, logger="billhound.ai"), pytest.raises(AIError) as info:
        p.complete(SYSTEM, SECRET)
    assert info.value.retryable is retryable
    assert info.value.truncated is truncated
    assert p.health()["ok"] is False
    assert all(SECRET not in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "error, kind",
    [(httpx.ConnectError("refused"), "connection_error"), (httpx.ReadTimeout("slow"), "timeout")],
)
def test_ollama_unreachable_is_retryable(error, kind):
    def handler(request):
        raise error

    with pytest.raises(AIError) as info:
        _ollama(handler).complete(SYSTEM, "hi")
    assert info.value.kind == kind and info.value.retryable


# ------------------------------------------------------ provider choice --
def test_anthropic_key_selects_claude_with_the_default_model():
    s = load_settings({"ANTHROPIC_API_KEY": " sk-ant-test "})
    assert (s.ai_provider, s.anthropic_api_key, s.ai_model) == ("anthropic", "sk-ant-test", MODEL)
    p = pick_provider(s)
    assert isinstance(p, AnthropicProvider)
    assert (p.name, p.model) == ("anthropic", MODEL)


def test_model_and_base_url_overrides_reach_the_provider():
    p = pick_provider(load_settings({
        "ANTHROPIC_API_KEY": "sk-ant-test",
        "BILLHOUND_AI_MODEL": "claude-opus-5-5",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:8099/",
    }))
    assert p.model == "claude-opus-5-5"
    assert str(p._client.base_url).rstrip("/") == "http://127.0.0.1:8099"


def test_ollama_url_selects_ollama_unless_a_key_is_also_set():
    s = load_settings({"OLLAMA_BASE_URL": "http://localhost:11434/"})
    assert (s.ai_provider, s.ollama_base_url) == ("ollama", "http://localhost:11434")
    p = pick_provider(s)
    assert isinstance(p, OllamaProvider) and (p.name, p.model) == ("ollama", "qwen3:8b")
    both = load_settings({"OLLAMA_BASE_URL": "http://localhost:11434", "ANTHROPIC_API_KEY": "sk-ant-test"})
    assert both.ai_provider == "anthropic"


@pytest.mark.parametrize("env", [{}, {"ANTHROPIC_API_KEY": "   "}, {"OLLAMA_BASE_URL": ""}])
def test_no_key_means_the_deterministic_fallback(env):
    s = load_settings(env)
    assert s.ai_provider == "deterministic"
    assert pick_provider(s) is None


@pytest.fixture()
def dotenv_keys(monkeypatch):
    """load_dotenv writes os.environ itself: register the keys so they are restored."""
    for key in ("ANTHROPIC_API_KEY", "BILLHOUND_AI_MODEL", "BILLHOUND_TEST_PAIR"):
        monkeypatch.setenv(key, "registered")
        monkeypatch.delenv(key)
    return monkeypatch


def _ai_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k in ("ANTHROPIC_API_KEY", "BILLHOUND_AI_MODEL")}


def test_dotenv_key_turns_drafting_over_to_claude(tmp_path, dotenv_keys):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Billhound\n\nANTHROPIC_API_KEY=\"sk-ant-from-dotenv\"\n"
        "BILLHOUND_AI_MODEL='claude-sonnet-5-5'\nBILLHOUND_TEST_PAIR=a=b\nnot a pair\n",
        encoding="utf-8",
    )
    load_dotenv(env_file)
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-from-dotenv"
    assert os.environ["BILLHOUND_TEST_PAIR"] == "a=b"
    p = pick_provider(load_settings(_ai_env()))
    assert isinstance(p, AnthropicProvider) and p.model == MODEL


def test_dotenv_never_overrides_the_real_environment(tmp_path, dotenv_keys):
    dotenv_keys.setenv("ANTHROPIC_API_KEY", "sk-ant-real")
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=sk-ant-from-file\n", encoding="utf-8")
    load_dotenv(env_file)
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-real"


def test_missing_dotenv_is_not_an_error(tmp_path, dotenv_keys):
    load_dotenv(tmp_path / "absent.env")
    assert "ANTHROPIC_API_KEY" not in os.environ


# ------------------------------------------ end to end: a key means Claude --
class _ClaudeStub:
    """Answers each skill's prompt the way a compliant model would."""

    def __init__(self):
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request):
        from billhound.ai import prompts

        self.requests.append(request)
        system, user = request["system"], request["messages"][0]["content"]
        data = json.loads(user.split("\n", 1)[1]) if system in (prompts.REMINDER_SYSTEM, prompts.BRIEF_SYSTEM) else {}
        if system == prompts.EXTRACT_SYSTEM:
            reply = {
                "client_name": "Maple & Co", "client_email": "accounts@mapleco.test", "currency": "USD",
                "items": [{"name": "Monthly retainer", "quantity": "1", "unit_amount": "600.00"}],
                "due_days": 30, "due_date": None, "note": "", "confidence": 0.93,
                "missing_fields": [], "warnings": [],
            }
        elif system == prompts.REMINDER_SYSTEM:
            number, amount = data["invoice_number"], data["amount_due"].split()[0]
            reply = {
                "subject": f"Invoice {number}: a quick nudge",
                "note": f"Hi {data['client_first_reference']}, invoice {number} for ${amount} is open. "
                        "You can pay here: {PAY_LINK}. Thanks!",
                "rationale": "Matches the stage.",
            }
        elif system == prompts.BRIEF_SYSTEM:
            stats = data["stats"]
            reply = {
                "headline": f"You're owed ${stats['outstanding']}",
                "brief_markdown": f"## Where you stand\nOpen invoices total ${stats['outstanding']}; "
                                  f"{stats['overdue_count']} are overdue.",
                "actions": ["Open the chase queue"],
            }
        else:
            reply = {"intent": "question", "reply": "Billhound drafts and chases invoices."}
        return _message(_text(json.dumps(reply)))


def test_with_a_claude_key_every_skill_is_drafted_by_claude(tmp_path):
    from fastapi.testclient import TestClient

    from billhound.api import create_app

    settings = load_settings({
        "BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db"), "ANTHROPIC_API_KEY": "sk-ant-test",
    })
    app = create_app(settings)
    state = app.state.billhound
    assert isinstance(state.provider, AnthropicProvider)
    stub = _ClaudeStub()
    state.provider = AnthropicProvider("sk-ant-test", settings.ai_model, settings.anthropic_base_url, client=stub)

    with TestClient(app) as client:
        assert client.get("/api/status").json()["ai_provider"] == "anthropic"
        extract = client.post("/api/invoices/extract", json={
            "text": "Invoice Maple & Co $600 for the monthly design retainer, net 30, accounts@mapleco.test",
        }).json()
        queue = client.get("/api/chase/queue").json()["queue"]
        brief = client.get("/api/brief", params={"force": "true"}).json()
        command = client.post("/api/command", json={"text": "zzz unparseable zzz"}).json()

    assert extract["source"] == "ai"
    assert queue and {item["reminder"]["source"] for item in queue} == {"ai"}
    assert brief["source"] == "ai"
    assert command["intent"] == "question"
    assert len(stub.requests) == 3 + len(queue)  # one call per skill use, no retries
    # Extraction, reminders and the brief ask for structured outputs; the
    # command router, whose reply feeds no domain model, does not.
    schema_for = {
        prompts.EXTRACT_SYSTEM: schemas.EXTRACT, prompts.REMINDER_SYSTEM: schemas.REMINDER,
        prompts.BRIEF_SYSTEM: schemas.BRIEF, prompts.ROUTE_SYSTEM: None,
    }
    for request in stub.requests:
        assert not {"temperature", "top_p", "top_k"} & request.keys()
        schema = schema_for[request["system"]]
        expected = {"effort": "low", **({"format": schema.format} if schema else {})}
        assert request["output_config"] == expected
        assert request["max_tokens"] >= 2048
        assert request["fallbacks"] == "default"
    assert {extract["telemetry"]["schema_enforced"], brief["telemetry"]["schema_enforced"]} == {True}
    assert {item["reminder"]["telemetry"]["schema_enforced"] for item in queue} == {True}
    assert state.provider.health()["ok"] is True
