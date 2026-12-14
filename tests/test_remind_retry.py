"""A refused reminder stays pending, and its retry writes the note only once.

PayPal documents that an "API caller can send only 2 reminders in a day", so a
refused POST /remind is routine. The documented contract (api.py): approving a
reminder PayPal refuses returns PayPal's error and leaves it pending; an
autopilot run lists the failure in ``errors``, logs ``reminder.error`` and
leaves the reminder pending for the next run. In sandbox mode remind() writes
Chase's message into the invoice's ``detail.note`` before it calls /remind, so
the retry must not put a second copy of it on the client's invoice.

The app runs in sandbox mode against a stateful fake of PayPal behind
``httpx.MockTransport``; no test touches the network.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import date, timedelta

import httpx
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings
from billhound.paypal.client import SandboxPayPal

INVOICE_ID = "INV2-RTRY-AAAA-BBBB-CCCC"
INVOICE_PATH = f"/v2/invoicing/invoices/{INVOICE_ID}"
ORIGINAL_NOTE = "Thanks for your business."
#: PayPal's documented 429 for POST /remind.
RATE_LIMITED = (
    429,
    {
        "name": "RATE_LIMIT_REACHED",
        "message": "Too many requests. Blocked due to rate limiting.",
        "debug_id": "e7931b94bbd3f",
        "details": [{"issue": "TOO_MANY_REQUESTS", "description": "Too many requests."}],
    },
)


class FakePayPal:
    """A sandbox account holding one SENT invoice, 5 days overdue (gentle stage).

    GET serves the invoice, a full-replacement PUT replaces its definable
    fields, and POST /remind answers from ``remind_replies``, then 204.
    """

    def __init__(self, *remind_replies: tuple[int, dict]) -> None:
        self.remind_replies = list(remind_replies)
        self.reminds = 0
        today = date.today()
        self.invoice: dict = {
            "id": INVOICE_ID,
            "status": "SENT",
            "detail": {
                "currency_code": "USD",
                "invoice_number": "0042",
                "invoice_date": (today - timedelta(days=35)).isoformat(),
                "note": ORIGINAL_NOTE,
                "payment_term": {
                    "term_type": "DUE_ON_DATE_SPECIFIED",
                    "due_date": (today - timedelta(days=5)).isoformat(),
                },
                "metadata": {"create_time": "2026-10-01T10:00:00Z"},
            },
            "primary_recipients": [
                {
                    "billing_info": {
                        "business_name": "Acme Co",
                        "email_address": "billing@acme.example.com",
                    }
                }
            ],
            "items": [
                {
                    "name": "Logo design",
                    "quantity": "1",
                    "unit_amount": {"currency_code": "USD", "value": "800.00"},
                }
            ],
            "amount": {"currency_code": "USD", "value": "800.00"},
            "due_amount": {"currency_code": "USD", "value": "800.00"},
        }

    @property
    def note(self) -> str:
        return self.invoice["detail"]["note"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        route = (request.method, request.url.path)
        if route == ("POST", "/v1/oauth2/token"):
            return httpx.Response(200, json={"access_token": "token", "expires_in": 32400})
        if route == ("GET", "/v2/invoicing/invoices"):
            return httpx.Response(200, json={"total_pages": 1, "items": [self.invoice]})
        if route == ("GET", INVOICE_PATH):
            return httpx.Response(200, json=self.invoice)
        if route == ("PUT", INVOICE_PATH):
            sent = json.loads(request.content)
            sent["detail"]["metadata"] = self.invoice["detail"]["metadata"]
            kept = {key: self.invoice[key] for key in ("id", "status", "due_amount")}
            self.invoice = {**sent, **kept}
            return httpx.Response(200, json=self.invoice)
        if route == ("POST", f"{INVOICE_PATH}/remind"):
            self.reminds += 1
            if self.remind_replies:
                status, body = self.remind_replies.pop(0)
                return httpx.Response(status, json=body)
            return httpx.Response(204)
        return httpx.Response(404, json={"name": "RESOURCE_NOT_FOUND", "message": "unrouted"})


@contextmanager
def sandbox_app(tmp_path, fake: FakePayPal):
    """The real app in sandbox mode, its SandboxPayPal wired to ``fake``."""
    settings = load_settings(
        {
            "BILLHOUND_MODE": "sandbox",
            "PAYPAL_CLIENT_ID": "test-client-id",
            "PAYPAL_CLIENT_SECRET": "test-client-secret",
            "BILLHOUND_DB": str(tmp_path / "retry.db"),
        }
    )
    app = create_app(settings)
    state = app.state.billhound
    state.gateway.close()
    state.gateway = SandboxPayPal(
        settings.paypal_client_id,
        settings.paypal_client_secret,
        settings.paypal_api_base,
        transport=httpx.MockTransport(fake),
    )
    with TestClient(app) as client:
        yield client, state.store


def test_refused_approval_stays_pending_and_the_retry_notes_once(tmp_path):
    fake = FakePayPal(RATE_LIMITED)
    with sandbox_app(tmp_path, fake) as (client, store):
        (item,) = client.get("/api/chase/queue").json()["queue"]
        reminder = item["reminder"]
        assert (item["invoice"]["id"], reminder["stage"]) == (INVOICE_ID, "gentle")

        refused = client.post(f"/api/chase/{reminder['id']}/approve", json={})
        assert refused.status_code == 429
        assert refused.json()["error"] == "RATE_LIMIT_REACHED"
        assert store.get_reminder(reminder["id"]).status == "pending"

        retried = client.post(f"/api/chase/{reminder['id']}/approve", json={})
        assert retried.status_code == 200
        assert store.get_reminder(reminder["id"]).status == "sent"

    assert fake.reminds == 2
    assert fake.note.count(reminder["note"]) == 1
    assert fake.note.endswith(ORIGINAL_NOTE) and fake.note.count(ORIGINAL_NOTE) == 1


def test_autopilot_reports_a_refused_reminder_and_sends_it_next_run(tmp_path):
    fake = FakePayPal(RATE_LIMITED)
    with sandbox_app(tmp_path, fake) as (client, store):
        assert client.post("/api/settings", json={"autopilot": True}).status_code == 200
        (item,) = client.get("/api/chase/queue").json()["queue"]
        reminder = item["reminder"]

        first = client.post("/api/chase/run").json()
        assert first["sent"] == 0
        assert len(first["errors"]) == 1 and "Too many requests" in str(first["errors"][0])
        assert store.get_reminder(reminder["id"]).status == "pending"
        events = client.get("/api/events").json()["events"]
        assert any(event["kind"] == "reminder.error" for event in events)

        second = client.post("/api/chase/run").json()
        assert (second["sent"], second["errors"]) == (1, [])
        assert store.get_reminder(reminder["id"]).status == "sent"

    assert fake.reminds == 2
    assert fake.note.count(reminder["note"]) == 1
    assert fake.note.endswith(ORIGINAL_NOTE) and fake.note.count(ORIGINAL_NOTE) == 1
