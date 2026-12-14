"""PayPal webhooks, end to end: POST /webhooks/paypal and the simulator's loopback.

Sandbox mode runs the real SandboxPayPal against a fake PayPal
(httpx.MockTransport): the signature is checked through PayPal's postback API,
the invoice is re-fetched, and nothing touches the network. Demo mode runs the
real simulator, whose changes come back through the same receiver.
"""

from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

import billhound.core.store as store_module
from billhound.api import create_app
from billhound.config import load_settings
from billhound.core.clock import Clock
from billhound.core.models import InvoiceDraftInput, InvoiceItem, ReminderDraft
from billhound.paypal import webhooks
from billhound.paypal.client import SandboxPayPal
from billhound.paypal.mock import MockPayPal

WEBHOOK_ID = "8PT597110X687430LKGECATA"
INVOICE_ID = "INV2-Z56S-5LLA-Q52L-CPZ5"
INVOICE_PATH = f"/v2/invoicing/invoices/{INVOICE_ID}"
VERIFY_PATH = "/v1/notifications/verify-webhook-signature"
CERT_URL = "https://api.sandbox.paypal.com/v1/notifications/certs/CERT-360caa42-fca2a594-1d93a270"
SETTLED = ("PAID", "MARKED_AS_PAID", "CANCELLED", "REFUNDED")


def paypal_invoice(status: str = "SENT", invoice_id: str = INVOICE_ID) -> dict:
    """An invoice as PayPal's v2 GET returns it."""
    today = date.today()
    due = "0.00" if status in SETTLED else "800.00"
    return {
        "id": invoice_id,
        "status": status,
        "detail": {
            "invoice_number": "0042",
            "currency_code": "USD",
            "invoice_date": (today - timedelta(days=35)).isoformat(),
            "payment_term": {"term_type": "DUE_ON_DATE_SPECIFIED",
                             "due_date": (today - timedelta(days=5)).isoformat()},
            "metadata": {"create_time": "2026-10-01T10:00:00Z"},
        },
        "primary_recipients": [{"billing_info": {"business_name": "Acme Co",
                                                 "email_address": "billing@acme.example.com"}}],
        "items": [{"name": "Logo design", "quantity": "1",
                   "unit_amount": {"currency_code": "USD", "value": "800.00"}}],
        "amount": {"currency_code": "USD", "value": "800.00"},
        "due_amount": {"currency_code": "USD", "value": due},
    }


class FakePayPal:
    """Just enough sandbox: OAuth, the postback check, invoices by id."""

    def __init__(self, *invoices: dict, verdict="SUCCESS") -> None:
        self.invoices = {inv["id"]: inv for inv in invoices} or {INVOICE_ID: paypal_invoice()}
        self.verdict = verdict  # "SUCCESS" | "FAILURE" | an httpx.Response | an exception
        self.invoice_reply: httpx.Response | None = None
        self.requests: list[httpx.Request] = []

    def calls(self, method: str, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if (r.method, r.url.path) == (method, path)]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        method, path = request.method, request.url.path
        if (method, path) == ("POST", "/v1/oauth2/token"):
            return httpx.Response(200, json={"access_token": "token", "expires_in": 32400})
        if (method, path) == ("POST", VERIFY_PATH):
            if isinstance(self.verdict, Exception):
                raise self.verdict
            if isinstance(self.verdict, httpx.Response):
                return self.verdict
            return httpx.Response(200, json={"verification_status": self.verdict})
        if method == "GET" and path.startswith("/v2/invoicing/invoices/"):
            if self.invoice_reply is not None:
                return self.invoice_reply
            invoice = self.invoices.get(path.rsplit("/", 1)[1])
            if invoice is None:
                return httpx.Response(404, json={"name": "RESOURCE_NOT_FOUND", "message": "no such invoice"})
            return httpx.Response(200, json=invoice)
        return httpx.Response(404, json={"name": "RESOURCE_NOT_FOUND", "message": "unrouted"})


def delivery(event_type: str = webhooks.EVENT_PAID, *, event_id: str = "WH-2WR32451HC0233532-67976317FL4543714",
             resource: dict | None = None) -> tuple[dict, bytes, dict]:
    """A delivery as PayPal makes one: its headers, the raw body, the event."""
    event = {
        "id": event_id,
        "event_version": "1.0",
        "create_time": "2026-11-04T18:00:00.000Z",
        "resource_type": "invoices",
        "resource_version": "2.0",
        "event_type": event_type,
        "summary": "An invoice was paid",
        "resource": {"invoice": resource or paypal_invoice("PAID")},
        "links": [{"href": f"https://api.sandbox.paypal.com/v1/notifications/webhooks-events/{event_id}",
                   "rel": "self", "method": "GET"}],
    }
    # Formatting PayPal's own way, byte for byte: the postback must not re-serialize it.
    body = json.dumps(event, indent=2).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "PAYPAL-TRANSMISSION-ID": "69cd13f0-d67a-11e5-baa3-778b53f4ae55",
        "PAYPAL-TRANSMISSION-TIME": "2026-11-04T18:00:01Z",
        "PAYPAL-TRANSMISSION-SIG": "lmI95Jx3Y9nhR5SJWlHVIWpg4AgFk7n9bCHSRxbrd8A9zrhdu2rMyFrmz==",
        "PAYPAL-CERT-URL": CERT_URL,
        "PAYPAL-AUTH-ALGO": "SHA256withRSA",
    }
    return headers, body, event


@pytest.fixture(autouse=True)
def _no_public_hosts(monkeypatch):
    monkeypatch.delenv("BILLHOUND_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("RENDER_EXTERNAL_HOSTNAME", raising=False)


@contextmanager
def sandbox_app(tmp_path, fake: FakePayPal, *, webhook_id: str = WEBHOOK_ID):
    """The real app in sandbox mode, its SandboxPayPal wired to ``fake``."""
    env = {
        "BILLHOUND_MODE": "sandbox",
        "PAYPAL_CLIENT_ID": "test-client-id",
        "PAYPAL_CLIENT_SECRET": "test-client-secret",
        "PAYPAL_WEBHOOK_ID": webhook_id,
        "BILLHOUND_DB": str(tmp_path / "sandbox.db"),
    }
    settings = load_settings(env)
    app = create_app(settings)
    state = app.state.billhound
    state.gateway.close()
    state.gateway = SandboxPayPal(
        settings.paypal_client_id,
        settings.paypal_client_secret,
        settings.paypal_api_base,
        transport=httpx.MockTransport(fake),
        webhook_id=settings.paypal_webhook_id,
    )
    with TestClient(app) as client:
        yield client, state


def post(client: TestClient, headers: dict, body: bytes, **extra_headers) -> httpx.Response:
    return client.post("/webhooks/paypal", content=body, headers={**headers, **extra_headers})


def activity(client: TestClient) -> list[dict]:
    return [e for e in client.get("/api/events?limit=100").json()["events"] if e["kind"] == "webhook.received"]


def pending_draft(state) -> ReminderDraft:
    return state.store.add_reminder(ReminderDraft(
        invoice_id=INVOICE_ID, invoice_number="0042", stage="gentle", tone="neutral",
        subject="Invoice 0042", note="A friendly nudge about invoice 0042 for $800.00."))


# ----------------------------------------------------- sandbox: verification --
def test_a_verified_event_applies_the_invoice_paypal_returns_now(tmp_path):
    fake = FakePayPal(paypal_invoice("PAID"))
    headers, body, event = delivery()
    with sandbox_app(tmp_path, fake) as (client, state):
        r = post(client, headers, body)
        assert r.status_code == 200
        assert r.json() == {
            "status": "applied", "seq": 1, "event_id": event["id"], "event_type": webhooks.EVENT_PAID,
            "invoice_id": INVOICE_ID, "invoice_status": "PAID", "simulated": False,
        }
        assert state.store.get_invoice(INVOICE_ID).status == "PAID"

        # The postback: every signature header, the webhook id, and the event.
        (verify,) = fake.calls("POST", VERIFY_PATH)
        assert verify.headers["Authorization"] == "Bearer token"
        assert verify.headers["Content-Type"] == "application/json"
        assert json.loads(verify.content) == {
            "auth_algo": "SHA256withRSA",
            "cert_url": CERT_URL,
            "transmission_id": headers["PAYPAL-TRANSMISSION-ID"],
            "transmission_sig": headers["PAYPAL-TRANSMISSION-SIG"],
            "transmission_time": headers["PAYPAL-TRANSMISSION-TIME"],
            "webhook_id": WEBHOOK_ID,
            "webhook_event": event,
        }
        assert body in verify.content  # spliced in verbatim, never re-serialized
        # Answered fast: one verification and one GET, no list sync.
        assert [(q.method, q.url.path) for q in fake.requests] == [
            ("POST", "/v1/oauth2/token"), ("POST", VERIFY_PATH), ("GET", INVOICE_PATH)]

        (row,) = activity(client)
        assert row["payload"] == {
            "event_type": webhooks.EVENT_PAID, "event_id": event["id"], "id": INVOICE_ID,
            "number": "0042", "status": "PAID", "days_overdue": 0, "simulated": False,
        }
        hooks = client.get("/api/status").json()["webhooks"]
        assert (hooks["verification"], hooks["seq"], hooks["last_event_type"]) == ("paypal", 1, webhooks.EVENT_PAID)


def test_an_unverified_event_is_refused_and_changes_nothing(tmp_path, caplog):
    fake = FakePayPal(paypal_invoice("PAID"), verdict="FAILURE")
    headers, body, _ = delivery()
    with sandbox_app(tmp_path, fake) as (client, state):
        with caplog.at_level(logging.WARNING, logger="billhound.webhooks"):
            r = post(client, headers, body)
        assert r.status_code == 400
        assert r.json()["error"] == "WEBHOOK_NOT_VERIFIED"
        assert "verification_status is FAILURE" in r.json()["message"]
        assert fake.calls("GET", INVOICE_PATH) == []
        assert state.store.get_invoice(INVOICE_ID) is None
        assert activity(client) == []
        assert client.get("/api/webhooks").json() == {"seq": 0, "events": []}
        assert "webhook rejected (paypal check)" in caplog.text
        assert "Acme" not in caplog.text and "Logo design" not in caplog.text  # never the body

        # A refusal is not remembered: once verifiable, the redelivery applies.
        fake.verdict = "SUCCESS"
        assert post(client, headers, body).json()["status"] == "applied"


@pytest.mark.parametrize("missing", [
    "PAYPAL-TRANSMISSION-ID", "PAYPAL-TRANSMISSION-TIME", "PAYPAL-TRANSMISSION-SIG",
    "PAYPAL-CERT-URL", "PAYPAL-AUTH-ALGO",
])
def test_a_delivery_without_paypals_signature_never_reaches_paypal(tmp_path, missing):
    fake = FakePayPal()
    headers, body, _ = delivery()
    del headers[missing]
    with sandbox_app(tmp_path, fake) as (client, _state):
        # The simulator's marker means nothing in sandbox mode.
        r = post(client, headers, body, **{"X-Billhound-Simulator": "anything"})
        assert r.status_code == 400
        assert missing in r.json()["message"]
    assert fake.requests == []


def test_odd_signature_headers_are_refused_without_a_paypal_call(tmp_path):
    fake = FakePayPal()
    headers, body, _ = delivery()
    with sandbox_app(tmp_path, fake) as (client, _state):
        r = post(client, headers, body, **{"PAYPAL-CERT-URL": "http://api.sandbox.paypal.com/cert"})
        assert r.status_code == 400 and "not an https URL" in r.json()["message"]
        r = post(client, headers, body, **{"PAYPAL-TRANSMISSION-ID": "x" * 51})
        assert r.status_code == 400 and "longer than PayPal sends" in r.json()["message"]
    assert fake.requests == []


def test_sandbox_without_a_webhook_id_refuses_every_event(tmp_path):
    fake = FakePayPal()
    headers, body, _ = delivery()
    with sandbox_app(tmp_path, fake, webhook_id="") as (client, _state):
        r = post(client, headers, body)
        assert r.status_code == 400
        assert "PAYPAL_WEBHOOK_ID is not set" in r.json()["message"]
        assert client.get("/api/status").json()["webhooks"]["verification"] == "unconfigured"
    assert fake.requests == []


@pytest.mark.parametrize("trouble", [
    httpx.Response(500, json={"name": "INTERNAL_SERVICE_ERROR", "message": "An internal service error occurred."}),
    httpx.Response(429, json={"name": "RATE_LIMIT_REACHED", "message": "Too many requests."}),
    httpx.ConnectError("connection refused"),
])
def test_paypal_unavailable_for_the_check_means_redeliver_later(tmp_path, trouble):
    fake = FakePayPal(paypal_invoice("PAID"), verdict=trouble)
    headers, body, _ = delivery()
    with sandbox_app(tmp_path, fake) as (client, state):
        r = post(client, headers, body)
        assert r.status_code == 503  # not a verdict: PayPal redelivers
        assert r.json()["error"] == "VERIFICATION_UNAVAILABLE"
        assert fake.calls("GET", INVOICE_PATH) == []
        assert client.get("/api/webhooks").json()["seq"] == 0
        fake.verdict = "SUCCESS"
        assert post(client, headers, body).json()["status"] == "applied"


def test_paypal_refusing_the_verification_request_is_not_verified(tmp_path):
    fake = FakePayPal(verdict=httpx.Response(400, json={
        "name": "INVALID_REQUEST", "message": "Request is not well-formed, syntactically incorrect, or violates schema."}))
    headers, body, _ = delivery()
    with sandbox_app(tmp_path, fake) as (client, _state):
        r = post(client, headers, body)
        assert r.status_code == 400
        assert r.json()["error"] == "WEBHOOK_NOT_VERIFIED"
        assert "INVALID_REQUEST" in r.json()["message"]


# --------------------------------------------------------- sandbox: effects --
@pytest.mark.parametrize("event_type, paypal_now, drafts_kept", [
    (webhooks.EVENT_CREATED, "DRAFT", True),
    (webhooks.EVENT_SCHEDULED, "SCHEDULED", True),
    (webhooks.EVENT_UPDATED, "SENT", True),
    (webhooks.EVENT_PAID, "PAID", False),
    (webhooks.EVENT_PAID, "PARTIALLY_PAID", False),  # any payment moves the balance a draft quotes
    (webhooks.EVENT_PAID, "PAYMENT_PENDING", False),
    (webhooks.EVENT_CANCELLED, "CANCELLED", False),
    (webhooks.EVENT_REFUNDED, "REFUNDED", False),
])
def test_each_invoicing_event_refreshes_the_cached_invoice(tmp_path, event_type, paypal_now, drafts_kept):
    fake = FakePayPal(paypal_invoice(paypal_now))
    headers, body, _ = delivery(event_type, resource=paypal_invoice("SENT"))
    with sandbox_app(tmp_path, fake) as (client, state):
        if event_type != webhooks.EVENT_CREATED:  # the cache's view from the last list sync
            state.store.upsert_invoices([SandboxPayPal._to_invoice(paypal_invoice("SENT"))])
        draft = pending_draft(state)
        r = post(client, headers, body)
        assert r.status_code == 200 and r.json()["invoice_status"] == paypal_now
        assert state.store.get_invoice(INVOICE_ID).status == paypal_now
        assert (state.store.get_reminder(draft.id) is not None) is drafts_kept
        (logged,) = client.get("/api/webhooks").json()["events"]
        assert (logged["event_type"], logged["invoice_id"], logged["status"], logged["source"], logged["outcome"]) == (
            event_type, INVOICE_ID, paypal_now, "paypal", "applied")


def test_a_late_redelivery_never_rolls_an_invoice_back(tmp_path):
    fake = FakePayPal(paypal_invoice("PAID"))  # PayPal now: paid
    headers, body, _ = delivery(webhooks.EVENT_UPDATED, resource=paypal_invoice("SENT"))  # an older event
    with sandbox_app(tmp_path, fake) as (client, state):
        assert post(client, headers, body).json()["invoice_status"] == "PAID"
        assert state.store.get_invoice(INVOICE_ID).status == "PAID"


def test_a_redelivered_event_is_applied_once(tmp_path):
    fake = FakePayPal(paypal_invoice("PAID"))
    headers, body, event = delivery()
    with sandbox_app(tmp_path, fake) as (client, _state):
        assert post(client, headers, body).json()["status"] == "applied"
        again = post(client, headers, body, **{"PAYPAL-TRANSMISSION-ID": "7f1d3e40-d67a-11e5-baa3-778b53f4ae55"})
        assert again.status_code == 200
        assert again.json() == {"status": "duplicate", "event_id": event["id"]}
        assert len(fake.calls("POST", VERIFY_PATH)) == 2  # verified before it is deduped
        assert len(fake.calls("GET", INVOICE_PATH)) == 1
        assert len(activity(client)) == 1
        assert client.get("/api/webhooks").json()["seq"] == 1


def test_concurrent_redeliveries_apply_once(tmp_path):
    fake = FakePayPal(paypal_invoice("PAID"))
    headers, body, _ = delivery()
    with sandbox_app(tmp_path, fake) as (client, state):
        start = threading.Barrier(4)
        outcomes: list[str] = []

        def deliver():
            start.wait()
            outcomes.append(state.webhooks.receive(headers, body).body["status"])

        threads = [threading.Thread(target=deliver) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(outcomes) == ["applied", "duplicate", "duplicate", "duplicate"]
        assert len(fake.calls("GET", INVOICE_PATH)) == 1
        assert len(activity(client)) == 1


def test_events_with_nothing_to_apply_are_acknowledged_once(tmp_path):
    fake = FakePayPal()
    with sandbox_app(tmp_path, fake) as (client, _state):
        headers, body, _ = delivery("PAYMENT.CAPTURE.COMPLETED", event_id="WH-CAPTURE-1")
        r = post(client, headers, body)
        assert r.status_code == 200 and r.json()["status"] == "ignored"
        assert "not an Invoicing event" in r.json()["reason"]
        assert post(client, headers, body).json()["status"] == "duplicate"  # no 3 days of retries

        headers, body, _ = delivery(event_id="WH-GONE-1", resource=paypal_invoice("PAID", "INV2-GONE"))
        r = post(client, headers, body)
        assert r.status_code == 200 and r.json()["status"] == "ignored"
        assert "not in this account" in r.json()["reason"]
        assert activity(client) == []
        assert [e["outcome"] for e in client.get("/api/webhooks").json()["events"]] == ["ignored", "ignored"]


def test_an_invoice_fetch_failure_means_redeliver_later(tmp_path):
    fake = FakePayPal(paypal_invoice("PAID"))
    fake.invoice_reply = httpx.Response(503, json={"name": "SERVICE_UNAVAILABLE", "message": "try later"})
    headers, body, _ = delivery()
    with sandbox_app(tmp_path, fake) as (client, state):
        r = post(client, headers, body)
        assert r.status_code == 503 and r.json()["error"] == "INVOICE_UNAVAILABLE"
        assert client.get("/api/webhooks").json()["seq"] == 0  # not remembered: the retry applies
        fake.invoice_reply = None
        assert post(client, headers, body).json()["status"] == "applied"
        assert state.store.get_invoice(INVOICE_ID).status == "PAID"


def test_malformed_deliveries_are_refused(tmp_path):
    fake = FakePayPal()
    headers, _, event = delivery()
    with sandbox_app(tmp_path, fake) as (client, _state):
        assert post(client, headers, b"not json").json()["error"] == "INVALID_JSON"
        assert post(client, headers, b"[1, 2]").json()["error"] == "INVALID_EVENT"
        assert post(client, headers, b"\xff\xfe{}").status_code == 400
        assert not fake.calls("POST", VERIFY_PATH)  # junk never costs a PayPal call
        nameless = json.dumps({k: v for k, v in event.items() if k != "id"}).encode()
        r = post(client, headers, nameless)
        assert r.status_code == 400 and r.json()["message"] == "the event has no id"
        huge = post(client, headers, b"{" + b" " * webhooks.MAX_BODY_BYTES + b"}")
        assert huge.status_code == 413 and huge.json()["error"] == "PAYLOAD_TOO_LARGE"


def test_paypal_may_deliver_under_any_public_host_name(tmp_path):
    fake = FakePayPal(paypal_invoice("PAID"))
    headers, body, _ = delivery()
    tunnel = {"Host": "quiet-river-1234.trycloudflare.com"}
    with sandbox_app(tmp_path, fake) as (client, _state):
        r = post(client, headers, body, **tunnel)
        assert r.status_code == 200 and r.json()["status"] == "applied"
        # The tunnel exposes nothing else of a sandbox-mode Billhound...
        assert client.get("/api/invoices", headers=tunnel).json()["error"] == "INVALID_HOST"
        assert client.post("/api/chase/run", headers=tunnel).json()["error"] == "INVALID_HOST"
        # ...and a page on another site still cannot post to the receiver.
        r = post(client, headers, body, Origin="https://evil.example")
        assert r.status_code == 403 and r.json()["error"] == "CROSS_SITE_REQUEST"


# ----------------------------------------------------- simulator: loopback --
@pytest.fixture()
def demo(tmp_path):
    settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "demo.db")})
    with TestClient(create_app(settings)) as client:
        yield client


def simulated(client: TestClient, after: int = 0) -> list[dict]:
    return client.get(f"/api/webhooks?after={after}").json()["events"]


NEW_DRAFT = {
    "client_name": "Juniper Design",
    "client_email": "hello@juniperdesign.test",
    "items": [{"name": "Poster", "quantity": "1", "unit_amount": "300.00"}],
    "term_days": 14,
}


def test_seeding_sends_no_webhooks(demo):
    assert simulated(demo) == []
    assert demo.get("/api/status").json()["webhooks"] == {
        "endpoint": "/webhooks/paypal", "verification": "simulator", "seq": 0,
        "last_event_type": None, "last_received_at": None,
    }


def test_every_simulated_change_comes_back_through_the_receiver(demo):
    created = demo.post("/api/invoices", json={"draft": NEW_DRAFT, "send": True}).json()
    queue = demo.get("/api/chase/queue").json()["queue"]
    reminder = next(q["reminder"] for q in queue if q["invoice"]["id"] == "MOCK-1006")
    assert demo.post(f"/api/chase/{reminder['id']}/approve", json={}).status_code == 200
    assert demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"}).status_code == 200
    assert demo.post("/api/invoices/MOCK-1003/record-payment", json={}).status_code == 200
    assert demo.post("/api/invoices/MOCK-1008/cancel").status_code == 200
    assert demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "refund"}).status_code == 200

    events = simulated(demo)
    assert [(e["event_type"], e["invoice_id"], e["status"]) for e in events] == [
        (webhooks.EVENT_CREATED, created["id"], "SENT"),  # re-fetched after the send went out
        (webhooks.EVENT_UPDATED, "MOCK-1006", "SENT"),  # the reminder rewrote the invoice note
        (webhooks.EVENT_PAID, "MOCK-1006", "PAID"),
        (webhooks.EVENT_PAID, "MOCK-1003", "MARKED_AS_PAID"),
        (webhooks.EVENT_CANCELLED, "MOCK-1008", "CANCELLED"),
        (webhooks.EVENT_REFUNDED, "MOCK-1006", "REFUNDED"),
    ]
    assert {(e["source"], e["outcome"]) for e in events} == {("simulator", "applied")}
    assert all(e["event_id"].startswith("WH-SIM-") for e in events)
    rows = activity(demo)
    assert len(rows) == 6 and all(r["payload"]["simulated"] is True for r in rows)
    # Delivered once the change was answered, as PayPal would: the newest row.
    kinds = [e["kind"] for e in demo.get("/api/events").json()["events"]]
    assert kinds[:2] == ["webhook.received", "demo.refunded"]


def test_a_webhook_row_says_how_overdue_its_invoice_is(demo):
    # PayPal has no "overdue" status (it is derived from the due date), so the
    # row logs the days overdue: the activity feed can then say "Overdue 10d"
    # as the invoice grid does, not "Awaiting payment".
    queue = demo.get("/api/chase/queue").json()["queue"]
    reminder = next(q["reminder"] for q in queue if q["invoice"]["id"] == "MOCK-1006")
    assert demo.post(f"/api/chase/{reminder['id']}/approve", json={}).status_code == 200
    (row,) = activity(demo)
    payload = row["payload"]
    assert (payload["event_type"], payload["status"], payload["days_overdue"]) == (webhooks.EVENT_UPDATED, "SENT", 10)
    (event,) = simulated(demo)
    assert event["days_overdue"] == 10
    assert demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"}).status_code == 200
    assert activity(demo)[0]["payload"]["days_overdue"] == 0  # paid: no longer overdue


def test_a_webhook_paid_on_the_simulator_retires_pending_drafts(demo):
    state = demo.app.state.billhound
    demo.get("/api/chase/queue")
    assert state.store.reminders_for("MOCK-1006", "pending")
    # The client pays "in PayPal": only the simulator and its webhook know.
    state.gateway.simulate_client_payment("MOCK-1006")
    assert state.gateway.pending_webhooks == 1
    demo.get("/api/status")  # the next request (the UI's poll) delivers it
    assert state.store.reminders_for("MOCK-1006", "pending") == []
    assert state.store.get_invoice("MOCK-1006").status == "PAID"
    assert demo.get("/api/status").json()["webhooks"]["seq"] == 1


def test_simulator_mode_accepts_only_its_own_signed_events(demo, tmp_path):
    gateway = demo.app.state.billhound.gateway
    invoice = gateway.get("MOCK-1006")
    at = Clock().now()

    # A PayPal-style delivery: PayPal can never vouch for a simulator book.
    headers, body, _ = delivery()
    r = post(demo, headers, body)
    assert r.status_code == 400 and "X-Billhound-Simulator" in r.json()["message"]
    # Another simulator's marker (another process's key), and a tampered body.
    stranger = MockPayPal(tmp_path / "other.db", Clock())
    headers, body = webhooks.simulator_delivery(stranger._webhook_key, webhooks.EVENT_PAID, invoice, at=at)
    assert post(demo, headers, body).status_code == 400
    headers, body = webhooks.simulator_delivery(gateway._webhook_key, webhooks.EVENT_PAID, invoice, at=at)
    assert post(demo, headers, body.replace(b"MOCK-1006", b"MOCK-1007")).status_code == 400
    assert simulated(demo) == []

    # Its own delivery takes the very same HTTP path, labeled as simulated.
    r = post(demo, headers, body)
    assert r.status_code == 200 and r.json()["status"] == "applied" and r.json()["simulated"] is True


def test_reset_forgets_the_old_books_webhooks(demo):
    demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"})
    assert demo.get("/api/status").json()["webhooks"]["seq"] == 1
    assert demo.post("/api/demo/reset").status_code == 200
    assert simulated(demo) == [] and demo.get("/api/status").json()["webhooks"]["seq"] == 0
    demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"})
    assert [e["seq"] for e in simulated(demo)] == [2]  # numbers keep rising for open pages


def test_a_failed_simulated_delivery_never_undoes_the_change(demo, caplog):
    def broken(headers, body):
        raise RuntimeError("receiver bug")

    demo.app.state.billhound.gateway.webhook_listener = broken
    with caplog.at_level(logging.WARNING, logger="billhound.webhooks"):
        r = demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"})
    assert r.status_code == 200 and r.json()["status"] == "PAID"
    assert "simulated webhook delivery failed: RuntimeError" in caplog.text


def test_refunds_need_a_paid_invoice(demo):
    r = demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "refund"})
    assert r.status_code == 422 and r.json()["error"] == "INVALID_INVOICE_STATUS"
    assert demo.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "shred"}).status_code == 422
    assert simulated(demo) == []


def test_the_webhook_log_pages_by_sequence_number(demo):
    for invoice_id in ("MOCK-1006", "MOCK-1008", "MOCK-1009"):
        demo.post("/api/demo/simulate", json={"invoice_id": invoice_id, "action": "pay"})
    assert [e["seq"] for e in simulated(demo)] == [1, 2, 3]
    assert [e["invoice_id"] for e in simulated(demo, after=2)] == ["MOCK-1009"]
    assert [e["seq"] for e in demo.get("/api/webhooks?limit=2").json()["events"]] == [2, 3]  # the newest
    assert demo.get("/api/webhooks?after=-1").status_code == 422
    assert demo.get("/api/webhooks?limit=0").status_code == 422


# ------------------------------------------------------- simulator: shapes --
def test_simulated_events_carry_paypals_event_and_invoice_shapes(tmp_path):
    gateway = MockPayPal(tmp_path / "mock.db", Clock())
    received: list[tuple[dict, bytes]] = []
    gateway.webhook_listener = lambda headers, body: received.append((headers, body))
    draft = InvoiceDraftInput(
        client_name="Maple & Co", client_email="accounts@mapleco.test", term_days=30, note="Thanks!",
        items=[InvoiceItem(name="Retainer", quantity="2", unit_amount="300.00")])
    invoice = gateway.create_draft(draft)
    gateway.send(invoice.id)  # PayPal documents no "sent" event
    gateway.simulate_client_payment(invoice.id, 0.5)
    gateway.simulate_client_payment(invoice.id)
    assert gateway.pending_webhooks == 3
    assert gateway.deliver_webhooks() == 3 and gateway.pending_webhooks == 0

    events = [json.loads(body) for _, body in received]
    assert [e["event_type"] for e in events] == [webhooks.EVENT_CREATED, webhooks.EVENT_PAID, webhooks.EVENT_PAID]
    for (headers, body), event in zip(received, events):
        assert set(event) == {"id", "event_version", "create_time", "resource_type", "resource_version",
                              "event_type", "summary", "resource", "links"}
        assert event["resource_type"] == "invoices" and event["summary"].startswith("Simulated:")
        assert webhooks.event_invoice_id(event) == invoice.id
        assert gateway.verify_webhook(headers, body).verified
        assert webhooks.header(headers, "paypal-transmission-id")  # PayPal's headers, any case
    # The resource parses with the sandbox client's own normalizer.
    current = gateway.get(invoice.id)
    parsed = SandboxPayPal._to_invoice(events[-1]["resource"]["invoice"])
    assert parsed.model_dump(exclude={"created_at", "paid_at"}) == current.model_dump(exclude={"created_at", "paid_at"})
    assert parsed.paid_at.date() == current.paid_at.date()
    partial = SandboxPayPal._to_invoice(events[1]["resource"]["invoice"])
    assert (partial.status, partial.due_amount) == ("PARTIALLY_PAID", "300.00")


def test_a_simulator_without_a_listener_makes_no_events(tmp_path):
    gateway = MockPayPal(tmp_path / "mock.db", Clock())  # the smoke tool's, the mock's own tests
    invoice = gateway.create_draft(InvoiceDraftInput(
        client_name="Acme", client_email="ap@acme.test", items=[InvoiceItem(name="Work", quantity="1", unit_amount="5")]))
    gateway.send(invoice.id)
    gateway.cancel(invoice.id)
    assert gateway.pending_webhooks == 0 and gateway.deliver_webhooks() == 0


def test_a_reminder_retry_that_changes_no_note_sends_no_update(tmp_path):
    gateway = MockPayPal(tmp_path / "mock.db", Clock())
    gateway.webhook_listener = lambda headers, body: None
    invoice = gateway.create_draft(InvoiceDraftInput(
        client_name="Acme", client_email="ap@acme.test", items=[InvoiceItem(name="Work", quantity="1", unit_amount="5")]))
    gateway.send(invoice.id)
    gateway.deliver_webhooks()
    gateway.remind(invoice.id, "Reminder", "Please pay invoice 0001.")
    gateway.remind(invoice.id, "Reminder", "Please pay invoice 0001.")  # e.g. after PayPal's daily cap
    assert gateway.pending_webhooks == 1  # one UPDATED, as one note PUT in sandbox


# ------------------------------------------------------------------- store --
def test_processed_ids_are_remembered_for_a_week(store, monkeypatch):
    real_now = store_module._utcnow
    monkeypatch.setattr(store_module, "_utcnow", lambda: real_now() - timedelta(days=8))
    assert store.record_webhook("WH-OLD", webhooks.EVENT_PAID, source="paypal", outcome="applied") == 1
    monkeypatch.setattr(store_module, "_utcnow", real_now)
    assert store.webhook_seen("WH-OLD")
    assert store.record_webhook("WH-NEW", webhooks.EVENT_PAID, source="paypal", outcome="applied") == 2
    assert not store.webhook_seen("WH-OLD")  # PayPal stopped redelivering it days ago
    assert store.record_webhook("WH-NEW", webhooks.EVENT_PAID, source="paypal", outcome="applied") is None
