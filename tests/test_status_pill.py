"""The header's status pills: GET /api/status says which brain drafts and which
PayPal the invoices live in, truthfully and cheaply.

- AI: "Claude connected (model)", "AI unavailable (HTTP 401) — deterministic
  drafts", "Deterministic drafts (no AI key)", or configured but not checked
  yet, from what the provider's last call (or the startup check) recorded.
- PayPal: "PayPal simulator" or "PayPal sandbox".
- Reading the status never calls a model; the startup check is one Models API
  read (no generation) against the Claude API only.

No network: a fake SDK client, or the real SDK over an httpx2 mock transport.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import anthropic
import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

import billhound.__main__ as entry
from billhound.ai.provider import AIError, AnthropicProvider, OllamaProvider, ai_status
from billhound.api import create_app
from billhound.config import load_settings

MODEL = "claude-sonnet-5-5"
_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls, status, error_type):
    body = {"type": "error", "error": {"type": error_type, "message": "server detail"}}
    return cls(f"Error code: {status}", response=httpx2.Response(status, request=_REQUEST, json=body), body=body)


def _reply(text: str):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", stop_details=None
    )


class FakeClaude:
    """messages.create / beta.messages.create answer from a script of outcomes;
    models.retrieve answers the startup check. Every call is counted."""

    def __init__(self, *outcomes, check=None):
        self.outcomes = list(outcomes)
        self.calls: list[str] = []
        self.check_outcome = check
        endpoint = SimpleNamespace(create=self._create)
        self.messages = endpoint
        self.beta = SimpleNamespace(messages=endpoint)
        self.models = SimpleNamespace(retrieve=self._retrieve)
        self.options: list[dict] = []

    def with_options(self, **options):
        self.options.append(options)
        return self

    def _create(self, **_request):
        self.calls.append("messages")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def _retrieve(self, model_id, **_kwargs):
        self.calls.append(f"models/{model_id}")
        if isinstance(self.check_outcome, BaseException):
            raise self.check_outcome
        return SimpleNamespace(id=model_id, type="model")


def _claude(*outcomes, check=None, base_url="https://api.anthropic.com"):
    fake = FakeClaude(*outcomes, check=check)
    return AnthropicProvider("sk-test", MODEL, base_url, client=fake), fake


# ------------------------------------------------------------ the label --
def test_no_key_means_deterministic_drafts():
    assert ai_status(None) == {
        "provider": "deterministic", "model": None, "state": "off",
        "label": "Deterministic drafts (no AI key)",
        "ok": None, "last_ok_at": None, "last_error": None,
    }


def test_a_key_nothing_has_used_yet_is_not_called_connected():
    p, _ = _claude()
    s = ai_status(p)
    assert (s["provider"], s["model"], s["state"]) == ("anthropic", MODEL, "untested")
    assert s["label"] == "Claude configured (claude-sonnet-5-5) · not checked yet"


def test_a_working_call_reads_claude_connected():
    p, _ = _claude(_reply("{}"))
    p.complete("system", "user")
    s = ai_status(p)
    assert (s["state"], s["label"]) == ("connected", "Claude connected (claude-sonnet-5-5)")
    assert s["ok"] is True and s["last_ok_at"] and s["last_error"] is None


def test_a_rejected_key_reads_ai_unavailable_with_the_http_status():
    p, _ = _claude(_status_error(anthropic.AuthenticationError, 401, "authentication_error"))
    with pytest.raises(AIError):
        p.complete("system", "user")
    s = ai_status(p)
    assert (s["state"], s["label"]) == ("unavailable", "AI unavailable (HTTP 401) — deterministic drafts")
    assert s["last_error"]["status"] == 401
    assert s["last_error"]["kind"] == "authentication_error"
    assert s["last_error"]["retryable"] is False


@pytest.mark.parametrize(
    "error, words",
    [
        (anthropic.APITimeoutError(request=_REQUEST), "timed out"),
        (anthropic.APIConnectionError(request=_REQUEST), "no connection"),
    ],
)
def test_a_failure_without_a_status_says_what_happened(error, words):
    p, _ = _claude(error)
    with pytest.raises(AIError):
        p.complete("system", "user")
    assert ai_status(p)["label"] == f"AI unavailable ({words}) — deterministic drafts"


def test_the_next_working_call_turns_the_pill_green_again():
    p, _ = _claude(_status_error(anthropic.RateLimitError, 429, "rate_limit_error"), _reply("{}"))
    with pytest.raises(AIError):
        p.complete("system", "user")
    assert ai_status(p)["state"] == "unavailable"
    p.complete("system", "user")
    assert ai_status(p)["label"] == "Claude connected (claude-sonnet-5-5)"


def test_ollama_is_named_as_itself():
    p = OllamaProvider(
        "http://ollama.test:11434", "qwen3:8b",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"message": {"content": "{}"}})),
    )
    assert ai_status(p)["label"] == "Ollama configured (qwen3:8b) · not checked yet"
    p.complete("system", "user")
    assert ai_status(p)["label"] == "Ollama connected (qwen3:8b)"


# ------------------------------------------------------ the startup check --
def test_startup_check_reads_the_model_and_generates_nothing():
    p, fake = _claude()
    p.check()
    assert fake.calls == [f"models/{MODEL}"]
    assert fake.options == [{"timeout": 10.0, "max_retries": 0}]  # quick, and never retried
    assert ai_status(p)["label"] == "Claude connected (claude-sonnet-5-5)"


@pytest.mark.parametrize(
    "error, status",
    [
        (_status_error(anthropic.AuthenticationError, 401, "authentication_error"), 401),
        (_status_error(anthropic.NotFoundError, 404, "not_found_error"), 404),  # an unknown model
    ],
)
def test_startup_check_records_a_bad_key_or_model_without_raising(error, status, caplog):
    p, _ = _claude(check=error)
    with caplog.at_level("WARNING", logger="billhound.ai"):
        p.check()  # never raises: the app starts anyway
    s = ai_status(p)
    assert s["label"] == f"AI unavailable (HTTP {status}) — deterministic drafts"
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "server detail" not in caplog.text  # status and type only


def test_startup_check_runs_for_a_model_without_the_server_side_fallback():
    # The check follows the endpoint, not the fallback: Claude Haiku 5.5 gets
    # no fallbacks parameter on the Claude API, and its key is still checked.
    fake = FakeClaude()
    p = AnthropicProvider("sk-test", "claude-haiku-5-5", client=fake)
    p.check()
    assert fake.calls == ["models/claude-haiku-5-5"]
    assert ai_status(p)["label"] == "Claude connected (claude-haiku-5-5)"


def test_startup_check_skips_a_gateway_behind_a_custom_base_url():
    # A proxy may not serve the Models API; its 404 would say nothing about drafting.
    p, fake = _claude(base_url="http://127.0.0.1:8099")
    p.check()
    assert fake.calls == []
    assert ai_status(p)["state"] == "untested"


def test_startup_check_through_the_real_sdk():
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path == f"/v1/models/{MODEL}":
            return httpx2.Response(200, json={
                "id": MODEL, "type": "model", "display_name": "Claude Sonnet 5.5",
                "created_at": "2026-09-01T00:00:00Z",
            })
        return httpx2.Response(404, json={"type": "error", "error": {"type": "not_found_error", "message": "?"}})

    client = anthropic.Anthropic(
        api_key="sk-test", base_url="https://api.anthropic.com", timeout=5.0, max_retries=1,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    p = AnthropicProvider("sk-test", MODEL, client=client)
    p.check()
    (req,) = seen
    assert (req.method, req.url.path) == ("GET", f"/v1/models/{MODEL}")
    assert ai_status(p)["state"] == "connected"


def test_startup_check_through_the_real_sdk_is_not_retried():
    seen = []

    def overloaded(request):
        seen.append(request)
        return httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})

    client = anthropic.Anthropic(
        api_key="sk-test", base_url="https://api.anthropic.com", timeout=5.0, max_retries=1,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(overloaded)),
    )
    p = AnthropicProvider("sk-test", MODEL, client=client)
    p.check()
    assert len(seen) == 1
    assert ai_status(p)["label"] == "AI unavailable (HTTP 529) — deterministic drafts"


def test_main_runs_the_check_in_the_background_only_with_a_provider():
    assert entry._check_ai_in_background(None) is None
    p, fake = _claude()
    thread = entry._check_ai_in_background(p)
    thread.join(5)
    assert not thread.is_alive() and thread.daemon
    assert fake.calls == [f"models/{MODEL}"]


# --------------------------------------------------------- GET /api/status --
@pytest.fixture()
def demo(tmp_path):
    settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")})
    with TestClient(create_app(settings)) as c:
        yield c


def test_keyless_status_names_the_simulator_and_the_templates(demo):
    s = demo.get("/api/status").json()
    assert s["gateway"] == {"kind": "simulator", "label": "PayPal simulator"}
    assert s["ai"]["state"] == "off" and s["ai"]["label"] == "Deterministic drafts (no AI key)"
    assert (s["ai_provider"], s["ai_model"]) == ("deterministic", None)  # the older fields stay
    assert s["shared_demo"] is None
    assert s["book_generation"] == 0


def test_sandbox_status_names_the_sandbox(tmp_path):
    settings = load_settings({
        "BILLHOUND_MODE": "sandbox", "PAYPAL_CLIENT_ID": "id", "PAYPAL_CLIENT_SECRET": "secret",
        "BILLHOUND_DB": str(tmp_path / "bh.db"),
    })
    with TestClient(create_app(settings)) as c:  # the gateway is lazy: no PayPal call here
        s = c.get("/api/status").json()
    assert s["gateway"] == {"kind": "sandbox", "label": "PayPal sandbox"}
    assert s["book_generation"] == 0 and s["shared_demo"] is None


def test_status_reports_a_failing_key_after_drafting_and_never_calls_claude_itself(tmp_path):
    settings = load_settings({
        "BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db"), "ANTHROPIC_API_KEY": "sk-ant-bad",
    })
    app = create_app(settings)
    state = app.state.billhound
    refusal = _status_error(anthropic.AuthenticationError, 401, "authentication_error")
    state.provider, fake = _claude(*[refusal] * 10)
    with TestClient(app) as c:
        for _ in range(3):
            assert c.get("/api/status").json()["ai"]["state"] == "untested"
        assert fake.calls == []  # polling the status is free

        queue = c.get("/api/chase/queue").json()["queue"]
        s = c.get("/api/status").json()

    assert {item["reminder"]["source"] for item in queue} == {"fallback"}  # templates stood in
    assert s["ai"]["label"] == "AI unavailable (HTTP 401) — deterministic drafts"
    assert s["ai"]["last_error"]["status"] == 401
    assert s["ai_provider"] == "anthropic" and s["ai_model"] == MODEL
    assert len(fake.calls) == len(queue)  # one call per draft, no retry of a bad key


def test_status_says_connected_once_claude_drafts(tmp_path):
    settings = load_settings({
        "BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db"), "ANTHROPIC_API_KEY": "sk-ant-ok",
    })
    app = create_app(settings)
    reply = _reply(json.dumps({
        "client_name": "Maple & Co", "client_email": "accounts@mapleco.test", "currency": "USD",
        "items": [{"name": "Monthly retainer", "quantity": "1", "unit_amount": "600.00"}],
        "due_days": 30, "due_date": None, "note": "", "confidence": 0.9, "missing_fields": [], "warnings": [],
    }))
    app.state.billhound.provider, _ = _claude(reply)
    with TestClient(app) as c:
        extract = c.post("/api/invoices/extract", json={"text": "Invoice Maple & Co $600, net 30, accounts@mapleco.test"}).json()
        s = c.get("/api/status").json()
    assert extract["source"] == "ai"
    assert (s["ai"]["state"], s["ai"]["label"]) == ("connected", "Claude connected (claude-sonnet-5-5)")
