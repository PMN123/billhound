"""`billhound webhooks register|list`: the operator's side of PayPal webhooks.

Every run goes through ``cli()`` exactly as the console script does, against
a fake PayPal (httpx.MockTransport); nothing touches the network.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import httpx
import pytest

import billhound.__main__ as entry
from billhound.config import load_settings
from billhound.paypal.webhooks import INVOICE_EVENT_TYPES

ROOT = Path(__file__).resolve().parents[1]
URL = "https://quiet-river-1234.trycloudflare.com/webhooks/paypal"
HOOK_ID = "8PT597110X687430LKGECATA"
CONFIG_KEYS = ("PAYPAL_CLIENT_ID", "PAYPAL_CLIENT_SECRET", "PAYPAL_API_BASE", "PAYPAL_WEBHOOK_ID", "BILLHOUND_MODE")


@pytest.fixture()
def env(monkeypatch, tmp_path):
    """Sandbox credentials only; no stray .env, everything restored afterwards."""
    monkeypatch.chdir(tmp_path)
    for key in CONFIG_KEYS:
        monkeypatch.setenv(key, "")  # records the real value for teardown...
        monkeypatch.delenv(key)  # ...so a load_dotenv() write is undone too
    monkeypatch.setenv("PAYPAL_CLIENT_ID", "client-id")
    monkeypatch.setenv("PAYPAL_CLIENT_SECRET", "client-secret")
    return monkeypatch


def hook(hook_id: str, url: str, events=INVOICE_EVENT_TYPES) -> dict:
    return {"id": hook_id, "url": url, "event_types": [{"name": n, "description": "..."} for n in events],
            "links": [{"href": f"https://api-m.sandbox.paypal.com/v1/notifications/webhooks/{hook_id}",
                       "rel": "self", "method": "GET"}]}


class FakeWebhooksAPI:
    def __init__(self, *, create_reply: httpx.Response | None = None, hooks: list | None = None,
                 token_reply: httpx.Response | None = None) -> None:
        self.create_reply = create_reply
        self.hooks = hooks or []
        self.token_reply = token_reply
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        route = (request.method, request.url.path)
        if route == ("POST", "/v1/oauth2/token"):
            return self.token_reply or httpx.Response(200, json={"access_token": "token", "expires_in": 32400})
        if route == ("POST", "/v1/notifications/webhooks"):
            if self.create_reply is not None:
                return self.create_reply
            sent = json.loads(request.content)
            return httpx.Response(201, json=hook(HOOK_ID, sent["url"], [e["name"] for e in sent["event_types"]]))
        if route == ("GET", "/v1/notifications/webhooks"):
            return httpx.Response(200, json={"webhooks": self.hooks})
        return httpx.Response(404, json={"name": "RESOURCE_NOT_FOUND", "message": "unrouted"})


def run(argv: list[str], fake: FakeWebhooksAPI | None = None) -> int:
    with pytest.raises(SystemExit) as stopped:
        entry.cli(argv, transport=httpx.MockTransport(fake) if fake else None)
    return stopped.value.code


def test_register_subscribes_the_six_invoicing_events(env, capsys):
    fake = FakeWebhooksAPI()
    assert run(["webhooks", "register", "--url", URL], fake) == 0
    create = next(r for r in fake.requests if r.url.path == "/v1/notifications/webhooks")
    assert create.method == "POST"
    assert str(create.url).startswith("https://api-m.sandbox.paypal.com/")
    assert create.headers["Authorization"] == "Bearer token"
    assert json.loads(create.content) == {"url": URL, "event_types": [{"name": n} for n in INVOICE_EVENT_TYPES]}
    out = capsys.readouterr()
    assert f"Registered PayPal webhook {HOOK_ID} for {URL}" in out.out
    assert out.out.strip().splitlines()[-1] == f"PAYPAL_WEBHOOK_ID={HOOK_ID}"
    assert out.err == ""


def test_register_names_the_value_to_replace(env, capsys):
    env.setenv("PAYPAL_WEBHOOK_ID", "OLDHOOK123")
    assert run(["webhooks", "register", "--url", URL], FakeWebhooksAPI()) == 0
    assert "PAYPAL_WEBHOOK_ID is OLDHOOK123 now; replace it" in capsys.readouterr().err


@pytest.mark.parametrize("url, problem", [
    ("http://hooks.example.com/webhooks/paypal", "HTTPS only"),
    ("not a url", "HTTPS only"),
    ("https://hooks.example.com:8443/webhooks/paypal", "port 443 only, not 8443"),
    ("https://localhost/webhooks/paypal", "cannot reach localhost"),
    ("https://127.0.0.1/webhooks/paypal", "cannot reach 127.0.0.1"),
    ("https://192.168.1.20/webhooks/paypal", "cannot reach 192.168.1.20"),
    ("https://billhound.localhost/webhooks/paypal", "cannot reach"),
    ("https://hooks.example.com/", "must end in /webhooks/paypal"),
    ("https://hooks.example.com/webhooks/paypal/", "drop the trailing slash"),
])
def test_register_refuses_urls_paypal_cannot_deliver_to(env, capsys, url, problem):
    fake = FakeWebhooksAPI()
    assert run(["webhooks", "register", "--url", url], fake) == 2
    assert problem in capsys.readouterr().err
    assert fake.requests == []


def test_register_keeps_the_webhook_paypal_already_has_for_that_url(env, capsys):
    exists = httpx.Response(400, json={"name": "WEBHOOK_URL_ALREADY_EXISTS",
                                       "message": "Webhook URL already exists.", "debug_id": "f2f1"})
    fake = FakeWebhooksAPI(create_reply=exists, hooks=[
        hook("OTHER1", "https://elsewhere.example/webhooks/paypal"), hook("4JH86294D6297924G", URL)])
    assert run(["webhooks", "register", "--url", URL], fake) == 0
    out = capsys.readouterr()
    assert "PayPal already has webhook 4JH86294D6297924G" in out.out
    assert out.out.strip().splitlines()[-1] == "PAYPAL_WEBHOOK_ID=4JH86294D6297924G"
    assert out.err == ""
    listed = next(r for r in fake.requests if r.method == "GET")
    assert listed.url.params["anchor_type"] == "APPLICATION"


def test_register_warns_when_the_existing_webhook_misses_events(env, capsys):
    exists = httpx.Response(400, json={"name": "WEBHOOK_URL_ALREADY_EXISTS", "message": "Webhook URL already exists."})
    fake = FakeWebhooksAPI(create_reply=exists, hooks=[hook("4JH86294D6297924G", URL, ["INVOICING.INVOICE.PAID"])])
    assert run(["webhooks", "register", "--url", URL], fake) == 0
    err = capsys.readouterr().err
    assert "does not get INVOICING.INVOICE.CANCELLED" in err and "INVOICING.INVOICE.PAID," not in err


@pytest.mark.parametrize("fake, words", [
    (FakeWebhooksAPI(create_reply=httpx.Response(400, json={
        "name": "WEBHOOK_NUMBER_LIMIT_EXCEEDED", "message": "Maximum number of webhooks exceeded."})),
     ["(WEBHOOK_NUMBER_LIMIT_EXCEEDED)", "10 per app"]),
    (FakeWebhooksAPI(token_reply=httpx.Response(401, json={
        "error": "invalid_client", "error_description": "Client Authentication failed"})),
     ["(invalid_client)", "SANDBOX app credentials"]),
])
def test_register_reports_paypals_refusals(env, capsys, fake, words):
    assert run(["webhooks", "register", "--url", URL], fake) == 1
    err = capsys.readouterr().err
    assert all(w in err for w in words), err


def test_webhooks_need_sandbox_credentials(env, capsys):
    env.delenv("PAYPAL_CLIENT_SECRET")
    fake = FakeWebhooksAPI()
    assert run(["webhooks", "list"], fake) == 2
    assert "PAYPAL_CLIENT_SECRET" in capsys.readouterr().err
    assert fake.requests == []


def test_webhooks_never_touch_the_live_api(env, capsys):
    env.setenv("PAYPAL_API_BASE", "https://api-m.paypal.com")
    fake = FakeWebhooksAPI()
    assert run(["webhooks", "register", "--url", URL], fake) == 2
    assert "LIVE" in capsys.readouterr().err
    assert fake.requests == []


def test_webhooks_read_the_dotenv_like_the_app(env, capsys, tmp_path):
    env.delenv("PAYPAL_CLIENT_ID")
    env.delenv("PAYPAL_CLIENT_SECRET")
    (tmp_path / ".env").write_text("PAYPAL_CLIENT_ID=from-dotenv\nPAYPAL_CLIENT_SECRET=s3cret\n", encoding="utf-8")
    fake = FakeWebhooksAPI()
    assert run(["webhooks", "list"], fake) == 0
    token = next(r for r in fake.requests if r.url.path == "/v1/oauth2/token")
    assert token.headers["Authorization"].startswith("Basic ")  # the .env app's credentials


def test_list_marks_the_configured_webhook(env, capsys):
    env.setenv("PAYPAL_WEBHOOK_ID", "4JH86294D6297924G")
    fake = FakeWebhooksAPI(hooks=[hook("OTHER1", "https://elsewhere.example/webhooks/paypal", []),
                                  hook("4JH86294D6297924G", URL)])
    assert run(["webhooks", "list"], fake) == 0
    assert capsys.readouterr().out.splitlines() == [
        "OTHER1  https://elsewhere.example/webhooks/paypal  (0 event types)",
        f"4JH86294D6297924G  {URL}  (6 event types)  <- PAYPAL_WEBHOOK_ID",
    ]


def test_list_without_webhooks_says_how_to_register(env, capsys):
    assert run(["webhooks", "list"], FakeWebhooksAPI()) == 0
    assert "billhound webhooks register --url https://<public host>/webhooks/paypal" in capsys.readouterr().out


# --------------------------------------------------------------- entry point --
def test_no_arguments_still_runs_the_app(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(entry, "main", lambda: calls.append("served"))
    entry.cli([])
    assert calls == ["served"]


def test_unknown_commands_are_usage_errors(capsys):
    with pytest.raises(SystemExit) as stopped:
        entry.cli(["webhook", "register"])
    assert stopped.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stopped:
        entry.cli(["webhooks", "register"])  # --url is required
    assert stopped.value.code == 2


def test_the_console_script_dispatches_subcommands():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["billhound"] == "billhound.__main__:cli"


# ------------------------------------------------------------------ config --
def test_the_webhook_id_setting():
    assert load_settings({}).paypal_webhook_id == ""
    assert load_settings({"PAYPAL_WEBHOOK_ID": f" {HOOK_ID} "}).paypal_webhook_id == HOOK_ID
    with pytest.raises(RuntimeError, match="is not a PayPal webhook id"):
        load_settings({"PAYPAL_WEBHOOK_ID": "WH-1234"})  # an event id, not a webhook id
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^#?\s*PAYPAL_WEBHOOK_ID=", text, re.M)
