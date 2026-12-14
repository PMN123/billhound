"""Tests for `billhound-smoke`, the sandbox proof pack (billhound.tools.smoke).

Every run goes through ``main()`` exactly as the console script does. Simulator
runs need nothing else; sandbox runs inject an ``httpx.MockTransport`` fake of
PayPal underneath the tracer, so no test ever touches the network.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import httpx
import pytest

from billhound.tools import smoke

INVOICE_ID = "INV2-SMK1-AAAA-BBBB-CCCC"
INVOICE_PATH = f"/v2/invoicing/invoices/{INVOICE_ID}"
TOKEN = "A21AA-secret-access-token"
DEFINABLE_KEYS = {
    "detail",
    "invoicer",
    "primary_recipients",
    "additional_recipients",
    "items",
    "configuration",
    "amount",
    "settings",
}
BAD_REQUEST = {
    "name": "INVALID_REQUEST",
    "message": "Request is not well-formed.",
    "debug_id": "abc123",
}
EXPIRED_TOKEN = (
    401,
    {"name": "AUTHENTICATION_FAILURE", "message": "Authentication failed.", "debug_id": "x"},
)


@pytest.fixture()
def env(monkeypatch, tmp_path):
    """Clean PayPal env; cwd in tmp so no stray .env is read and nothing lands in the repo."""
    monkeypatch.chdir(tmp_path)
    for key in ("PAYPAL_CLIENT_ID", "PAYPAL_CLIENT_SECRET", "PAYPAL_API_BASE", "BILLHOUND_MODE"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


@pytest.fixture()
def simulator(env):
    env.setenv("BILLHOUND_MODE", "demo")
    return env


@pytest.fixture()
def sandbox(env):
    env.setenv("PAYPAL_CLIENT_ID", "test-client-id-0000")
    env.setenv("PAYPAL_CLIENT_SECRET", "test-client-secret")
    env.setenv("BILLHOUND_MODE", "sandbox")
    return env


class FakeSandbox:
    """Just enough PayPal Invoicing v2 for one smoke run, as an httpx handler.

    ``fail`` maps (method, path) to a queue consumed one request at a time:
    a (status, body) entry is an error reply, ``None`` answers normally.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.invoice: dict = {}
        self.fail: dict[tuple[str, str], list[tuple[int, dict] | None]] = {}

    def _reply(self, status: int, body: dict | None = None) -> httpx.Response:
        headers = {"Paypal-Debug-Id": f"dbg{len(self.requests):04d}"}
        if body is None:
            return httpx.Response(status, headers=headers)
        return httpx.Response(status, json=body, headers=headers)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = (request.method, request.url.path)
        queue = self.fail.get(key)
        if queue:
            spec = queue.pop(0)
            if spec is not None:
                return self._reply(*spec)
        if key == ("POST", "/v1/oauth2/token"):
            token = {"access_token": TOKEN, "token_type": "Bearer", "expires_in": 32400}
            return self._reply(200, token)
        if key == ("POST", "/v2/invoicing/generate-next-invoice-number"):
            return self._reply(200, {"invoice_number": "0042"})
        if key == ("POST", "/v2/invoicing/invoices"):
            body = json.loads(request.content)
            body["detail"]["payment_term"]["due_date"] = "2026-12-04"
            body["detail"]["metadata"] = {
                "invoicer_view_url": f"https://www.sandbox.paypal.com/invoice/details/{INVOICE_ID}"
            }
            value = body["items"][0]["unit_amount"]["value"]
            self.invoice = {
                "id": INVOICE_ID,
                "status": "DRAFT",
                **body,
                "amount": {"currency_code": "USD", "value": value},
            }
            return self._reply(201, self.invoice)
        if key == ("POST", f"{INVOICE_PATH}/send"):
            view = f"https://www.sandbox.paypal.com/invoice/p/#{INVOICE_ID}"
            self.invoice["status"] = "SENT"
            self.invoice["detail"]["metadata"]["recipient_view_url"] = view
            return self._reply(200, {"rel": "payer-view", "href": view, "method": "GET"})
        if key == ("GET", INVOICE_PATH):
            return self._reply(200, self.invoice)
        if key == ("PUT", INVOICE_PATH):
            # Full replacement: definable fields from the body, read-only ones kept.
            body = json.loads(request.content)
            body["detail"]["metadata"] = self.invoice["detail"]["metadata"]
            self.invoice = {
                "id": INVOICE_ID,
                "status": self.invoice["status"],
                **body,
                "amount": self.invoice["amount"],
            }
            return self._reply(200, self.invoice)
        if key == ("POST", f"{INVOICE_PATH}/remind"):
            return self._reply(204)
        if key == ("POST", f"{INVOICE_PATH}/cancel"):
            self.invoice["status"] = "CANCELLED"
            return self._reply(204)
        return self._reply(404, {"name": "RESOURCE_NOT_FOUND", "message": "unrouted"})


def run_json(capsys, *args, transport=None):
    code = smoke.main(["--json", *args], transport=transport)
    out = capsys.readouterr().out
    return code, json.loads(out), out


def checks(report: dict) -> dict[str, str]:
    return {check["check"]: check["result"] for check in report["checks"]}


# ---------------------------------------------------------------- simulator --
def test_simulator_run_passes_with_one_line_per_lifecycle_step(simulator, capsys):
    code, report, _ = run_json(capsys)

    assert code == 0
    assert report["ok"] is True and report["failure"] is None
    assert report["mode"] == "simulator" and report["api_base"] is None
    invoice_id = report["invoice"]["id"]
    assert [(c["step"], c["method"], c["path"], c["status"]) for c in report["calls"]] == [
        ("create", "POST", "/v2/invoicing/invoices", "SIMULATED"),
        ("send", "POST", f"/v2/invoicing/invoices/{invoice_id}/send", "SIMULATED"),
        ("note", "PUT", f"/v2/invoicing/invoices/{invoice_id}", "SKIPPED"),
        ("remind", "POST", f"/v2/invoicing/invoices/{invoice_id}/remind", "SIMULATED"),
        ("state", "GET", f"/v2/invoicing/invoices/{invoice_id}", "SIMULATED"),
        ("cancel", "POST", f"/v2/invoicing/invoices/{invoice_id}/cancel", "SIMULATED"),
        ("cancel", "GET", f"/v2/invoicing/invoices/{invoice_id}", "SIMULATED"),
    ]
    assert [c["fields"].get("status") for c in report["calls"]] == [
        "DRAFT", "SENT", None, None, "SENT", None, "CANCELLED",
    ]
    assert report["calls"][0]["fields"]["number"] == report["invoice"]["number"]
    assert report["invoice"]["status"] == "CANCELLED"
    assert report["invoice"]["total"] == "1.00"
    assert report["recipient_email"] == smoke.DEFAULT_RECIPIENT
    assert report["reminder"]["note"].startswith("Hi, a friendly reminder from Billhound")
    results = checks(report)
    assert results.pop("invoice is CANCELLED") == "pass"
    # "skipped" while the simulator's remind() leaves detail.note alone, "pass"
    # once it writes the note the way the sandbox client does.
    note_check = results.pop("reminder text is in detail.note")
    assert note_check in {"skipped", "pass"}
    if note_check == "pass":
        assert results == {"original note kept below the reminder": "pass"}
    else:
        assert results == {}


def test_simulator_keep_amount_and_recipient(simulator, capsys):
    code, report, _ = run_json(
        capsys, "--keep", "--amount", "12.5", "--recipient-email", "buyer@example.com"
    )

    assert code == 0
    assert [c["step"] for c in report["calls"]] == ["create", "send", "note", "remind", "state"]
    assert report["keep"] is True
    assert report["invoice"]["status"] == "SENT"
    assert report["invoice"]["total"] == "12.50"
    assert report["recipient_email"] == "buyer@example.com"


def test_simulator_reminder_quotes_the_amount_as_people_read_it(simulator, capsys):
    code, report, _ = run_json(capsys, "--amount", "1250")
    assert code == 0
    assert report["invoice"]["total"] == "1250.00"  # the data form stays plain
    assert "invoice" in report["reminder"]["subject"] and report["reminder"]["subject"].endswith("for $1,250.00")
    assert f"invoice {report['invoice']['number']} for $1,250.00 is due" in report["reminder"]["note"]


def test_simulator_text_trace_is_labelled_and_leaves_no_files(simulator, capsys, tmp_path):
    assert smoke.main([]) == 0

    out = capsys.readouterr().out
    assert "SIMULATOR" in out
    assert out.count("SIMULATED") >= 6
    assert "PUT /v2/invoicing/invoices/MOCK-0001" in out
    assert "PASS  6 simulated PayPal calls" in out
    assert list(tmp_path.iterdir()) == []  # never the app's data/billhound.db


# ------------------------------------------------------------------ sandbox --
def test_sandbox_run_traces_every_http_call(sandbox, capsys):
    fake = FakeSandbox()
    code, report, out = run_json(capsys, transport=httpx.MockTransport(fake))

    assert code == 0, report["failure"]
    assert report["mode"] == "sandbox"
    assert report["api_base"] == "https://api-m.sandbox.paypal.com"
    assert [(c["step"], c["method"], c["path"], c["status"]) for c in report["calls"]] == [
        ("auth", "POST", "/v1/oauth2/token", 200),
        ("create", "POST", "/v2/invoicing/generate-next-invoice-number", 200),
        ("create", "POST", "/v2/invoicing/invoices", 201),
        ("send", "POST", f"{INVOICE_PATH}/send", 200),
        ("send", "GET", INVOICE_PATH, 200),
        ("note", "GET", INVOICE_PATH, 200),
        ("note", "PUT", INVOICE_PATH, 200),
        ("remind", "POST", f"{INVOICE_PATH}/remind", 204),
        ("state", "GET", INVOICE_PATH, 200),
        ("cancel", "POST", f"{INVOICE_PATH}/cancel", 204),
        ("cancel", "GET", INVOICE_PATH, 200),
    ]
    assert all(c["ok"] and c["debug_id"] for c in report["calls"])
    create = report["calls"][2]["fields"]
    assert (create["id"], create["number"], create["status"]) == (INVOICE_ID, "0042", "DRAFT")
    assert report["calls"][3]["fields"]["link"].endswith(INVOICE_ID)

    reminder = report["reminder"]["note"]
    put = report["calls"][6]
    assert put["query"] == "send_to_recipient=false&send_to_invoicer=false"
    assert put["fields"]["note"].startswith(reminder)
    assert "detail" in put["fields"]["sent"]
    assert set(put["fields"]["sent"]) <= DEFINABLE_KEYS
    assert "amount" in put["fields"]["sent"]  # full replacement keeps the breakdown
    sent_note = json.loads(fake.requests[6].content)["detail"]["note"]
    assert sent_note.startswith(reminder) and sent_note.endswith(smoke.ORIGINAL_NOTE)

    assert checks(report) == {
        "reminder text is in detail.note": "pass",
        "original note kept below the reminder": "pass",
        "invoice is CANCELLED": "pass",
    }
    assert report["invoice"]["status"] == "CANCELLED"
    assert report["links"] == {
        "client_view": f"https://www.sandbox.paypal.com/invoice/p/#{INVOICE_ID}",
        "merchant_view": f"https://www.sandbox.paypal.com/invoice/details/{INVOICE_ID}",
    }
    assert TOKEN not in out and "test-client-secret" not in out


def test_sandbox_text_trace_shows_the_note_put(sandbox, capsys):
    assert smoke.main([], transport=httpx.MockTransport(FakeSandbox())) == 0

    out = capsys.readouterr().out
    assert "SANDBOX - real API calls to PayPal sandbox at https://api-m.sandbox.paypal.com" in out
    assert "test...0000" in out  # client id masked
    assert f"PUT {INVOICE_PATH}?send_to_recipient=false&send_to_invoicer=false" in out
    assert "PASS  11 PayPal API calls, no failures" in out
    assert TOKEN not in out


def test_sandbox_stops_at_first_failure_with_the_paypal_error_body(sandbox, capsys):
    fake = FakeSandbox()
    error = {
        "name": "UNPROCESSABLE_ENTITY",
        "message": "The requested action could not be performed.",
        "debug_id": "f00dfeed1234",
        "details": [{"issue": "FAKE_ISSUE", "description": "fake failure for this test"}],
    }
    fake.fail[("POST", f"{INVOICE_PATH}/remind")] = [(422, error)]
    code, report, _ = run_json(capsys, transport=httpx.MockTransport(fake))

    assert code == 1
    assert report["ok"] is False
    failure = report["failure"]
    assert (failure["step"], failure["method"], failure["status"]) == ("remind", "POST", 422)
    assert failure["path"] == f"{INVOICE_PATH}/remind"
    assert failure["error"] == error
    assert "FAKE_ISSUE" in failure["message"]
    assert report["calls"][-1]["step"] == "remind"  # stopped: no state read, no cancel
    assert not any(r.url.path.endswith("/cancel") for r in fake.requests)


def test_sandbox_failure_text_prints_the_error_body(sandbox, capsys):
    fake = FakeSandbox()
    fake.fail[("POST", "/v2/invoicing/invoices")] = [
        (400, BAD_REQUEST)
    ]
    assert smoke.main([], transport=httpx.MockTransport(fake)) == 1

    out = capsys.readouterr().out
    assert "FAIL  at step create: POST /v2/invoicing/invoices -> 400" in out
    assert "PayPal error body:" in out
    assert '"name": "INVALID_REQUEST"' in out


def test_sandbox_note_put_failure_fails_the_run_although_remind_carries_on(sandbox, capsys):
    fake = FakeSandbox()
    fake.fail[("PUT", INVOICE_PATH)] = [
        (400, BAD_REQUEST)
    ]
    code, report, _ = run_json(capsys, transport=httpx.MockTransport(fake))

    assert code == 1
    failure = report["failure"]
    assert (failure["step"], failure["method"], failure["status"]) == ("note", "PUT", 400)
    assert failure["error"]["name"] == "INVALID_REQUEST"
    # remind() is best effort about the note, so PayPal's reminder still went out.
    last_two = [(c["step"], c["status"]) for c in report["calls"][-2:]]
    assert last_two == [("note", 400), ("remind", 204)]


def test_sandbox_401_then_token_refresh_is_not_a_failure(sandbox, capsys):
    fake = FakeSandbox()
    fake.fail[("GET", INVOICE_PATH)] = [EXPIRED_TOKEN]
    code, report, _ = run_json(capsys, transport=httpx.MockTransport(fake))

    assert code == 0, report["failure"]
    send = [(c["step"], c["method"], c["status"]) for c in report["calls"][3:7]]
    assert send == [
        ("send", "POST", 200),
        ("send", "GET", 401),
        ("auth", "POST", 200),
        ("send", "GET", 200),
    ]


def test_sandbox_failed_token_refresh_is_reported_as_the_cause(sandbox, capsys):
    fake = FakeSandbox()
    fake.fail[("GET", INVOICE_PATH)] = [EXPIRED_TOKEN]
    rejected = {"error": "invalid_client", "error_description": "Client Authentication failed"}
    fake.fail[("POST", "/v1/oauth2/token")] = [None, (401, rejected)]
    code, report, _ = run_json(capsys, transport=httpx.MockTransport(fake))

    assert code == 1
    failure = report["failure"]
    where = (failure["step"], failure["path"], failure["status"])
    assert where == ("auth", "/v1/oauth2/token", 401)
    assert failure["error"] == rejected
    assert "SANDBOX app credentials" in failure["message"]  # the client's own hint


# --------------------------------------------------------------------- CLI --
def test_sandbox_mode_without_keys_is_a_config_error(env, capsys):
    env.setenv("BILLHOUND_MODE", "sandbox")

    assert smoke.main([]) == 2
    assert "PAYPAL_CLIENT_ID" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args", [["--amount", "abc"], ["--amount", "0"], ["--recipient-email", "nobody"]]
)
def test_bad_arguments_are_usage_errors(simulator, args):
    with pytest.raises(SystemExit) as exc:
        smoke.main(args)
    assert exc.value.code == 2


def test_console_script_is_registered():
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert pyproject["project"]["scripts"]["billhound-smoke"] == "billhound.tools.smoke:main"
