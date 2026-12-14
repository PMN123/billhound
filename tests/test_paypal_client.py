"""Tests for the real PayPal Invoicing v2 client (SandboxPayPal).

No network is ever touched: every test wires the client to an
``httpx.MockTransport`` backed by :class:`FakePayPal`, a request-recording
route table, and asserts on the exact requests the client produced.
"""

from __future__ import annotations

import base64
import json
import os
import time
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from billhound.core.models import (
    InvoiceDraftInput,
    InvoiceItem,
    STATUS_DRAFT,
    STATUS_MARKED_AS_PAID,
    STATUS_SENT,
)
from billhound.paypal.base import PayPalError, PayPalGateway
from billhound.paypal.client import SandboxPayPal, _merge_note

API_BASE = "https://api-m.sandbox.paypal.com"
CLIENT_ID = "test-client-id"
CLIENT_SECRET = "test-client-secret"

TOKEN_PATH = "/v1/oauth2/token"
INVOICES_PATH = "/v2/invoicing/invoices"
GENERATE_PATH = "/v2/invoicing/generate-next-invoice-number"

#: PayPal's documented 429 for POST /remind (its 2-reminders-a-day cap).
RATE_LIMITED = (
    429,
    {
        "name": "RATE_LIMIT_REACHED",
        "message": "Too many requests. Blocked due to rate limiting.",
        "debug_id": "e7931b94bbd3f",
        "details": [{"issue": "TOO_MANY_REQUESTS", "description": "Too many requests."}],
    },
)


# ------------------------------------------------------------------ fixtures --
class FakePayPal:
    """Request-recording handler for ``httpx.MockTransport``.

    The token endpoint is built in (each fetch mints ``token-1``, ``token-2``,
    ...); everything else is served from a (method, path) route table. A route
    may queue several responses — they are consumed in order and the last one
    repeats — or be a callable ``request -> httpx.Response``.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.token_count = 0
        self._routes: dict[tuple[str, str], list] = {}

    def route(self, method: str, path: str, *responses) -> None:
        self._routes[(method.upper(), path)] = list(responses)

    @property
    def token_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == TOKEN_PATH]

    @property
    def api_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path != TOKEN_PATH]

    def requests_to(self, path: str) -> list[httpx.Request]:
        return [r for r in self.api_requests if r.url.path == path]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == TOKEN_PATH:
            self.token_count += 1
            return httpx.Response(
                200,
                json={
                    "scope": "https://uri.paypal.com/services/invoicing",
                    "access_token": f"token-{self.token_count}",
                    "token_type": "Bearer",
                    "app_id": "APP-80W284485P519543T",
                    "expires_in": 32400,
                    "nonce": "test-nonce",
                },
            )
        queue = self._routes.get((request.method, request.url.path))
        if not queue:
            return httpx.Response(
                404,
                json={
                    "name": "RESOURCE_NOT_FOUND",
                    "message": f"unrouted: {request.method} {request.url.path}",
                    "debug_id": "fake",
                },
            )
        spec = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(spec):
            return spec(request)
        status, body = spec
        if body is None:
            return httpx.Response(status)
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)


def make_client(fake: FakePayPal) -> SandboxPayPal:
    return SandboxPayPal(
        CLIENT_ID, CLIENT_SECRET, API_BASE, transport=httpx.MockTransport(fake)
    )


def payload(request: httpx.Request) -> dict:
    return json.loads(request.read().decode() or "{}")


def invoice_body(
    *,
    invoice_id: str = "INV2-AAAA-BBBB-CCCC-DDDD",
    status: str = "DRAFT",
    number: str = "0042",
    currency: str = "USD",
    value: str = "800.00",
    due_value: str | None = None,
    pay_link: str | None = None,
    payment_date: str | None = None,
) -> dict:
    """A full invoice payload, as GET /v2/invoicing/invoices/{id} returns it."""
    metadata = {
        "create_time": "2026-11-01T10:00:00Z",
        "last_update_time": "2026-11-02T09:30:00Z",
    }
    if pay_link is not None:
        metadata["recipient_view_url"] = pay_link
    body: dict = {
        "id": invoice_id,
        "status": status,
        "detail": {
            "currency_code": currency,
            "invoice_number": number,
            "invoice_date": "2026-11-01",
            "note": "Thanks for your business.",
            "payment_term": {"term_type": "NET_30", "due_date": "2026-12-01"},
            "metadata": metadata,
        },
        "invoicer": {"email_address": "merchant@business.example.com"},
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
                "unit_amount": {"currency_code": currency, "value": value},
            }
        ],
        "amount": {"currency_code": currency, "value": value},
    }
    if due_value is not None:
        body["due_amount"] = {"currency_code": currency, "value": due_value}
    if payment_date is not None:
        body["payments"] = {
            "paid_amount": {"currency_code": currency, "value": value},
            "transactions": [
                {
                    "payment_id": "EXTR-86F38350LX4353815",
                    "type": "EXTERNAL",
                    "method": "OTHER",
                    "payment_date": payment_date,
                    "amount": {"currency_code": currency, "value": value},
                }
            ],
        }
    return body


def sparse_item(invoice_id: str, number: str, *, issue: str, value: str = "500.00") -> dict:
    """A list-endpoint item: fewer fields than a full GET, notably no items[]."""
    return {
        "id": invoice_id,
        "status": "UNPAID",
        "detail": {
            "currency_code": "USD",
            "invoice_number": number,
            "invoice_date": issue,
            "payment_term": {"due_date": "2026-10-15"},
        },
        "amount": {"currency_code": "USD", "value": value},
        "due_amount": {"currency_code": "USD", "value": value},
        "primary_recipients": [
            {"billing_info": {"email_address": "client@example.com"}}
        ],
    }


def make_draft(**overrides) -> InvoiceDraftInput:
    base = dict(
        client_name="Acme Co",
        client_email="billing@acme.example.com",
        currency="USD",
        items=[InvoiceItem(name="Logo design", quantity="2", unit_amount="400.00")],
        term_days=30,
        note="Thanks!",
    )
    base.update(overrides)
    return InvoiceDraftInput(**base)


class StoredInvoice:
    """One invoice held by the fake: GET returns it, a PUT replaces it.

    Mirrors the documented full-replacement PUT: the stored invoice becomes
    the PUT body plus the read-only fields PayPal keeps (id, status, metadata).
    """

    def __init__(self, body: dict) -> None:
        self.body = body
        self.puts: list[dict] = []

    def get(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=self.body)

    def put(self, request: httpx.Request) -> httpx.Response:
        sent = payload(request)
        self.puts.append(sent)
        detail = {**sent["detail"], "metadata": self.body["detail"]["metadata"]}
        self.body = {"id": self.body["id"], "status": self.body["status"], **sent, "detail": detail}
        return httpx.Response(200, json=self.body)


@pytest.fixture()
def eastern_daylight_time():
    """Run with the process's local zone at UTC-4 (a POSIX TZ: no tz database)."""
    if not hasattr(time, "tzset"):
        pytest.skip("needs time.tzset")
    old = os.environ.get("TZ")
    os.environ["TZ"] = "EDT4"
    time.tzset()
    yield
    if old is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old
    time.tzset()


# -------------------------------------------------------------------- tests --
def test_construction_makes_no_requests():
    fake = FakePayPal()
    client = make_client(fake)
    assert isinstance(client, PayPalGateway)
    assert client.mode == "sandbox"
    assert fake.requests == []


def test_token_fetched_once_and_cached_across_calls():
    fake = FakePayPal()
    fake.route(
        "GET", f"{INVOICES_PATH}/INV2-A", (200, invoice_body(invoice_id="INV2-A"))
    )
    client = make_client(fake)

    client.get("INV2-A")
    client.get("INV2-A")

    assert fake.token_count == 1
    token_request = fake.token_requests[0]
    expected_basic = "Basic " + base64.b64encode(
        f"{CLIENT_ID}:{CLIENT_SECRET}".encode()
    ).decode()
    assert token_request.headers["Authorization"] == expected_basic
    assert token_request.read() == b"grant_type=client_credentials"
    assert "application/x-www-form-urlencoded" in token_request.headers["Content-Type"]
    # Both API calls reuse the cached bearer token.
    gets = fake.requests_to(f"{INVOICES_PATH}/INV2-A")
    assert len(gets) == 2
    assert all(r.headers["Authorization"] == "Bearer token-1" for r in gets)


def test_401_refreshes_token_once_and_retries_the_call():
    fake = FakePayPal()

    def invoice_route(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") == "Bearer token-1":
            return httpx.Response(
                401,
                json={"name": "AUTHENTICATION_FAILURE", "message": "Token expired."},
            )
        return httpx.Response(
            200, json=invoice_body(invoice_id="INV2-R", status="SENT")
        )

    fake.route("GET", f"{INVOICES_PATH}/INV2-R", invoice_route)
    client = make_client(fake)

    invoice = client.get("INV2-R")

    assert invoice.id == "INV2-R"
    assert invoice.status == STATUS_SENT
    assert fake.token_count == 2  # initial fetch + one refresh, nothing more
    gets = fake.requests_to(f"{INVOICES_PATH}/INV2-R")
    assert len(gets) == 2  # original call + exactly one retry
    assert gets[0].headers["Authorization"] == "Bearer token-1"
    assert gets[1].headers["Authorization"] == "Bearer token-2"


def test_create_draft_generates_number_and_builds_spec_payload():
    fake = FakePayPal()
    fake.route("POST", GENERATE_PATH, (200, {"invoice_number": "0042"}))
    fake.route(
        "POST",
        INVOICES_PATH,
        (201, invoice_body(invoice_id="INV2-NEW", number="0042", status="DRAFT")),
    )
    client = make_client(fake)

    invoice = client.create_draft(make_draft())  # no number, term_days=30

    assert len(fake.requests_to(GENERATE_PATH)) == 1
    create_request = fake.requests_to(INVOICES_PATH)[0]
    body = payload(create_request)
    assert body["detail"]["currency_code"] == "USD"
    assert body["detail"]["invoice_number"] == "0042"
    assert body["detail"]["note"] == "Thanks!"
    assert body["detail"]["payment_term"] == {"term_type": "NET_30"}
    assert body["primary_recipients"][0]["billing_info"] == {
        "email_address": "billing@acme.example.com",
        "business_name": "Acme Co",
    }
    assert body["items"] == [
        {
            "name": "Logo design",
            "quantity": "2",  # a string, never a JSON number
            "unit_amount": {"currency_code": "USD", "value": "400.00"},
        }
    ]
    # PayPal's documented way to omit invoicer: fill it from the API caller's
    # account (sending both is a 422).
    assert "invoicer" not in body
    assert body["configuration"] == {"auto_populate_invoicer": True}
    assert create_request.headers["Prefer"] == "return=representation"
    assert create_request.headers.get("PayPal-Request-Id")
    assert (invoice.id, invoice.number, invoice.status) == (
        "INV2-NEW",
        "0042",
        STATUS_DRAFT,
    )
    assert invoice.total == "800.00"
    assert invoice.client_email == "billing@acme.example.com"


def test_create_draft_uses_dated_term_for_non_net_days():
    fake = FakePayPal()
    fake.route(
        "POST", INVOICES_PATH, (201, invoice_body(invoice_id="INV2-14", number="0099"))
    )
    client = make_client(fake)

    client.create_draft(make_draft(number="0099", term_days=14))

    assert fake.requests_to(GENERATE_PATH) == []  # caller-supplied number
    body = payload(fake.requests_to(INVOICES_PATH)[0])
    assert body["detail"]["invoice_number"] == "0099"
    assert body["detail"]["payment_term"] == {
        "term_type": "DUE_ON_DATE_SPECIFIED",
        "due_date": (date.today() + timedelta(days=14)).isoformat(),
    }


def test_create_draft_follows_href_when_201_body_is_link_only():
    fake = FakePayPal()
    fake.route(
        "POST",
        INVOICES_PATH,
        (
            201,
            {
                "rel": "self",
                "href": f"{API_BASE}{INVOICES_PATH}/INV2-LINKED",
                "method": "GET",
            },
        ),
    )
    fake.route(
        "GET",
        f"{INVOICES_PATH}/INV2-LINKED",
        (200, invoice_body(invoice_id="INV2-LINKED", number="0100")),
    )
    client = make_client(fake)

    invoice = client.create_draft(make_draft(number="0100"))

    assert invoice.id == "INV2-LINKED"
    assert invoice.status == STATUS_DRAFT
    assert len(fake.requests_to(f"{INVOICES_PATH}/INV2-LINKED")) == 1


def test_send_accepts_202_empty_body_and_refetches_invoice():
    fake = FakePayPal()
    view_url = "https://www.sandbox.paypal.com/invoice/p/INV2-S"
    fake.route("POST", f"{INVOICES_PATH}/INV2-S/send", (202, None))
    fake.route(
        "GET",
        f"{INVOICES_PATH}/INV2-S",
        (200, invoice_body(invoice_id="INV2-S", status="SENT", pay_link=view_url)),
    )
    client = make_client(fake)

    invoice = client.send("INV2-S")

    send_request = fake.requests_to(f"{INVOICES_PATH}/INV2-S/send")[0]
    assert payload(send_request) == {
        "send_to_invoicer": False,
        "send_to_recipient": True,
    }
    assert len(fake.requests_to(f"{INVOICES_PATH}/INV2-S")) == 1  # follow-up GET
    assert invoice.status == STATUS_SENT
    assert invoice.pay_link == view_url


def test_get_reads_both_paypal_page_links():
    """The invoicer's view is the UI's "Open in PayPal"; the payer's, "Client view"."""
    fake = FakePayPal()
    body = invoice_body(invoice_id="INV2-V", status="SENT",
                        pay_link="https://www.sandbox.paypal.com/invoice/p/#INV2-V")
    body["detail"]["metadata"]["invoicer_view_url"] = "https://www.sandbox.paypal.com/invoice/details/INV2-V"
    fake.route("GET", f"{INVOICES_PATH}/INV2-V", (200, body))
    invoice = make_client(fake).get("INV2-V")
    assert invoice.merchant_link == "https://www.sandbox.paypal.com/invoice/details/INV2-V"
    assert invoice.pay_link == "https://www.sandbox.paypal.com/invoice/p/#INV2-V"
    body["detail"]["metadata"]["invoicer_view_url"] = 42  # junk is dropped, never echoed
    assert make_client(fake).get("INV2-V").merchant_link is None


def test_list_invoices_merges_pages_and_normalizes_sparse_items():
    fake = FakePayPal()
    page1 = {
        "total_items": 3,
        "total_pages": 2,
        "items": [
            sparse_item("INV2-1", "0001", issue="2026-09-10"),
            sparse_item("INV2-2", "0002", issue="2026-09-20"),
        ],
        "links": [
            {"rel": "next", "href": f"{API_BASE}{INVOICES_PATH}?page=2", "method": "GET"}
        ],
    }
    page2 = {
        "total_items": 3,
        "total_pages": 2,
        "items": [sparse_item("INV2-3", "0003", issue="2026-10-05")],
    }
    fake.route("GET", INVOICES_PATH, (200, page1), (200, page2))
    client = make_client(fake)

    invoices = client.list_invoices()

    list_requests = fake.requests_to(INVOICES_PATH)
    assert len(list_requests) == 2  # two pages, no per-invoice GETs
    assert list_requests[0].url.params["page"] == "1"
    assert list_requests[0].url.params["page_size"] == "100"
    assert list_requests[0].url.params["total_required"] == "true"
    assert list_requests[1].url.params["page"] == "2"
    assert [inv.id for inv in invoices] == ["INV2-3", "INV2-2", "INV2-1"]  # newest first
    assert all(inv.items == [] for inv in invoices)  # list payloads carry no items[]
    assert invoices[0].status == "UNPAID"
    assert invoices[0].total == "500.00"
    assert invoices[0].due_date == date(2026, 10, 15)
    assert invoices[0].client_name == "client"  # email-prefix fallback
    assert invoices[0].client_email == "client@example.com"


def test_error_mapping_carries_name_debug_id_and_first_issue():
    fake = FakePayPal()
    fake.route(
        "GET",
        f"{INVOICES_PATH}/INV2-X",
        (
            422,
            {
                "name": "INVALID_REQUEST",
                "message": "Request is not well-formed, syntactically incorrect, or violates schema.",
                "details": [
                    {
                        "issue": "DUPLICATE_INVOICE_NUMBER",
                        "description": "Invoice number already exists.",
                    }
                ],
                "debug_id": "abc",
            },
        ),
    )
    client = make_client(fake)

    with pytest.raises(PayPalError) as exc_info:
        client.get("INV2-X")

    error = exc_info.value
    assert error.name == "INVALID_REQUEST"
    assert error.status_code == 422
    assert error.debug_id == "abc"
    assert "Request is not well-formed" in error.message
    assert "DUPLICATE_INVOICE_NUMBER" in error.message


def test_error_mapping_degrades_to_text_snippet_for_non_json_body():
    fake = FakePayPal()
    fake.route("GET", f"{INVOICES_PATH}/INV2-Y", (500, "<html>Server Error</html>"))
    client = make_client(fake)

    with pytest.raises(PayPalError) as exc_info:
        client.get("INV2-Y")

    error = exc_info.value
    assert error.status_code == 500
    assert "Server Error" in error.message


def test_record_payment_uses_invoice_currency_then_refetches():
    fake = FakePayPal()
    sent = invoice_body(
        invoice_id="INV2-P", status="SENT", currency="EUR", value="450.00",
        due_value="450.00",
    )
    paid = invoice_body(
        invoice_id="INV2-P", status="MARKED_AS_PAID", currency="EUR", value="450.00",
        due_value="0.00", payment_date="2026-11-02",  # date-only, as PayPal sends it
    )
    fake.route("GET", f"{INVOICES_PATH}/INV2-P", (200, sent), (200, paid))
    fake.route(
        "POST",
        f"{INVOICES_PATH}/INV2-P/payments",
        (200, {"payment_id": "EXTR-86F38350LX4353815"}),
    )
    client = make_client(fake)

    invoice = client.record_payment("INV2-P", "450.00", note="wire ref 991")

    assert [r.url.path for r in fake.api_requests] == [
        f"{INVOICES_PATH}/INV2-P",           # currency lookup
        f"{INVOICES_PATH}/INV2-P/payments",  # the recording itself
        f"{INVOICES_PATH}/INV2-P",           # refresh
    ]
    pay_request = fake.requests_to(f"{INVOICES_PATH}/INV2-P/payments")[0]
    assert payload(pay_request) == {
        "method": "OTHER",
        "amount": {"currency_code": "EUR", "value": "450.00"},
        "note": "wire ref 991",
    }
    assert invoice.status == STATUS_MARKED_AS_PAID
    assert invoice.due_amount == "0.00"
    # Date-only payment_date becomes midnight UTC.
    assert invoice.paid_at == datetime(2026, 11, 2, tzinfo=timezone.utc)


def test_remind_writes_note_into_invoice_then_nudges():
    """PayPal ignores custom remind text, so Chase's message must be PUT into
    detail.note first (full definable object, read-only keys stripped, original
    note preserved, no update email) before the remind notification fires."""
    fake = FakePayPal()
    body = invoice_body(invoice_id="INV2-M", status="SENT", due_value="800.00")
    fake.route("GET", f"{INVOICES_PATH}/INV2-M", (200, body))
    fake.route("PUT", f"{INVOICES_PATH}/INV2-M", (200, body))
    fake.route("POST", f"{INVOICES_PATH}/INV2-M/remind", (204, None))
    client = make_client(fake)

    assert client.remind("INV2-M", "Invoice 0042 is due", "Friendly nudge.") is None

    put_request = fake.requests_to(f"{INVOICES_PATH}/INV2-M")[-1]
    assert put_request.method == "PUT"
    assert put_request.url.params["send_to_recipient"] == "false"
    put_body = payload(put_request)
    # Reminder text leads; the original invoice note is preserved below it.
    assert put_body["detail"]["note"] == "Friendly nudge.\n\n———\nThanks for your business."
    # Read-only keys are never echoed back; definable sections are.
    assert "metadata" not in put_body["detail"]
    assert "status" not in put_body and "due_amount" not in put_body
    assert put_body["amount"] == body["amount"]
    assert put_body["primary_recipients"][0]["billing_info"]["email_address"]
    assert put_body["items"][0]["name"] == "Logo design"

    remind_request = fake.requests_to(f"{INVOICES_PATH}/INV2-M/remind")[0]
    assert payload(remind_request) == {
        "subject": "Invoice 0042 is due",
        "note": "Friendly nudge.",
        "send_to_recipient": True,
    }


def test_remind_still_nudges_when_note_update_fails():
    fake = FakePayPal()
    fake.route("GET", f"{INVOICES_PATH}/INV2-M", (200, invoice_body(invoice_id="INV2-M", status="SENT")))
    fake.route(
        "PUT",
        f"{INVOICES_PATH}/INV2-M",
        (422, {"name": "UNPROCESSABLE_ENTITY", "message": "no", "debug_id": "x"}),
    )
    fake.route("POST", f"{INVOICES_PATH}/INV2-M/remind", (204, None))
    client = make_client(fake)

    client.remind("INV2-M", "s", "n")  # must not raise

    assert len(fake.requests_to(f"{INVOICES_PATH}/INV2-M/remind")) == 1


def test_note_put_keeps_invoice_level_breakdown_and_settings():
    """The PUT replaces the whole invoice: leaving ``amount`` out would drop
    the invoice-level shipping, custom amount and discount (changing what the
    client owes), and leaving ``settings`` out would reset the display settings.
    The values are PayPal's own update example."""
    fake = FakePayPal()
    body = invoice_body(invoice_id="INV2-B", status="SENT", value="60.00")
    body["amount"] = {
        "currency_code": "USD",
        "value": "74.21",
        "breakdown": {
            "item_total": {"currency_code": "USD", "value": "60.00"},
            "custom": {
                "label": "Packing Charges",
                "amount": {"currency_code": "USD", "value": "10.00"},
            },
            "shipping": {
                "amount": {"currency_code": "USD", "value": "10.00"},
                "tax": {"name": "Sales Tax", "percent": "7.25"},
            },
            "discount": {"invoice_discount": {"percent": "5"}},
        },
    }
    body["settings"] = {
        "invoice_item_settings": [
            {"field_name": "ITEM_DATE", "display_preference": {"hidden": True}}
        ]
    }
    fake.route("GET", f"{INVOICES_PATH}/INV2-B", (200, body))
    fake.route("PUT", f"{INVOICES_PATH}/INV2-B", (200, body))
    fake.route("POST", f"{INVOICES_PATH}/INV2-B/remind", (204, None))

    make_client(fake).remind("INV2-B", "s", "Friendly nudge.")

    put_request = next(r for r in fake.api_requests if r.method == "PUT")
    put_body = payload(put_request)
    assert put_body["amount"] == body["amount"]
    assert put_body["settings"] == body["settings"]


def test_note_put_drops_auto_populate_flag_when_echoing_the_invoicer():
    fake = FakePayPal()
    body = invoice_body(invoice_id="INV2-F", status="SENT")
    body["configuration"] = {"allow_tip": True, "auto_populate_invoicer": True}
    fake.route("GET", f"{INVOICES_PATH}/INV2-F", (200, body))
    fake.route("PUT", f"{INVOICES_PATH}/INV2-F", (200, body))
    fake.route("POST", f"{INVOICES_PATH}/INV2-F/remind", (204, None))

    make_client(fake).remind("INV2-F", "s", "Friendly nudge.")

    put_body = payload(next(r for r in fake.api_requests if r.method == "PUT"))
    assert put_body["invoicer"] == body["invoicer"]
    assert put_body["configuration"] == {"allow_tip": True}  # both together are a 422


def test_remind_retry_after_rate_limit_writes_the_note_once():
    """remind() writes the note, then /remind hits PayPal's daily cap; the
    app keeps the reminder pending, and its retry must not stack the text."""
    fake = FakePayPal()
    path = f"{INVOICES_PATH}/INV2-M"
    paypal = StoredInvoice(invoice_body(invoice_id="INV2-M", status="SENT"))
    fake.route("GET", path, paypal.get)
    fake.route("PUT", path, paypal.put)
    fake.route("POST", f"{path}/remind", RATE_LIMITED, (204, None))
    client = make_client(fake)

    with pytest.raises(PayPalError) as exc_info:
        client.remind("INV2-M", "s", "Friendly nudge.")
    assert (exc_info.value.name, exc_info.value.status_code) == ("RATE_LIMIT_REACHED", 429)
    client.remind("INV2-M", "s", "Friendly nudge.")  # the retry goes through

    assert len(fake.requests_to(f"{path}/remind")) == 2
    assert len(paypal.puts) == 1  # the retry found its note already written
    assert paypal.body["detail"]["note"] == "Friendly nudge.\n\n———\nThanks for your business."


def test_note_holds_one_reminder_above_the_merchant_note():
    fake = FakePayPal()
    path = f"{INVOICES_PATH}/INV2-M"
    paypal = StoredInvoice(invoice_body(invoice_id="INV2-M", status="SENT"))
    fake.route("GET", path, paypal.get)
    fake.route("PUT", path, paypal.put)
    fake.route("POST", f"{path}/remind", (204, None))
    client = make_client(fake)

    client.remind("INV2-M", "s", "Friendly nudge.")
    client.remind("INV2-M", "s", "Friendly nudge.")  # same text again: no PUT
    client.remind("INV2-M", "s", "Second, firmer nudge.")

    assert [put["detail"]["note"] for put in paypal.puts] == [
        "Friendly nudge.\n\n———\nThanks for your business.",
        "Second, firmer nudge.\n\n———\nThanks for your business.",
    ]


def test_merge_note_never_cuts_the_merchant_note():
    assert _merge_note("", "Nudge.") == "Nudge."
    assert _merge_note("Nudge.", "Nudge.") == "Nudge."
    long_note = "x" * 3990  # leaves 4 of PayPal's 4000 chars beside the separator
    merged = _merge_note(long_note, "A friendly nudge about invoice 0042.")
    assert merged == "A f…\n\n———\n" + long_note  # the message gives way
    assert len(merged) == 4000
    full = "y" * 4000
    assert _merge_note(full, "Nudge.") == full  # no room: the note is left alone


def test_remind_never_puts_when_the_get_holds_no_invoice():
    """A 2xx HTML page must not become a blind full-replacement PUT of a note
    alone (that would wipe the invoice); the nudge itself still goes out."""
    fake = FakePayPal()
    path = f"{INVOICES_PATH}/INV2-M"
    fake.route("GET", path, (200, "<html>ok</html>"))
    fake.route("POST", f"{path}/remind", (204, None))

    make_client(fake).remind("INV2-M", "s", "Friendly nudge.")

    assert [r.method for r in fake.requests_to(path)] == ["GET"]
    assert len(fake.requests_to(f"{path}/remind")) == 1


@pytest.mark.parametrize("reply", [(200, "<html>ok</html>"), (200, None), (200, {})])
def test_2xx_reply_without_an_invoice_raises_instead_of_a_phantom(reply):
    fake = FakePayPal()
    fake.route("GET", f"{INVOICES_PATH}/INV2-Z", reply)
    fake.route("POST", f"{INVOICES_PATH}/INV2-Z/send", (202, None))
    client = make_client(fake)

    for call in (lambda: client.get("INV2-Z"), lambda: client.send("INV2-Z")):
        with pytest.raises(PayPalError) as exc_info:
            call()
        assert (exc_info.value.name, exc_info.value.status_code) == ("GATEWAY_ERROR", 502)


def test_list_page_that_is_not_json_raises_instead_of_an_empty_book():
    fake = FakePayPal()
    fake.route("GET", INVOICES_PATH, (200, "<html>Down for maintenance</html>"))

    with pytest.raises(PayPalError) as exc_info:
        make_client(fake).list_invoices()

    assert (exc_info.value.name, exc_info.value.status_code) == ("GATEWAY_ERROR", 502)
    assert "maintenance" in exc_info.value.message


def test_list_of_an_empty_account_and_entries_without_id():
    fake = FakePayPal()
    fake.route("GET", INVOICES_PATH, (200, {"total_items": 0, "total_pages": 0, "links": []}))
    assert make_client(fake).list_invoices() == []

    fake = FakePayPal()
    page = {
        "total_pages": 1,
        "items": [sparse_item("INV2-1", "0001", issue="2026-09-10"), {"status": "SENT"}],
    }
    fake.route("GET", INVOICES_PATH, (200, page))
    assert [inv.id for inv in make_client(fake).list_invoices()] == ["INV2-1"]


@pytest.mark.parametrize(
    ("paypal_status", "status", "due"),
    [
        ("SHARED", "SENT", "800.00"),
        ("PAID_EXTERNAL", "MARKED_AS_PAID", "0.00"),
        ("AUTO_CANCELLED", "CANCELLED", "0.00"),
        ("MARKED_AS_REFUNDED", "REFUNDED", "0.00"),
        ("REFUNDED_EXTERNAL", "REFUNDED", "0.00"),
        ("PARTIALLY_REFUNDED", "PARTIALLY_REFUNDED", "0.00"),
        ("UNPAID", "UNPAID", "800.00"),
    ],
)
def test_statuses_outside_the_model_are_normalized(paypal_status, status, due):
    """No due/paid amount in the payload, so ``due`` comes from the status."""
    fake = FakePayPal()
    body = invoice_body(invoice_id="INV2-ST", status=paypal_status)
    fake.route("GET", f"{INVOICES_PATH}/INV2-ST", (200, body))

    invoice = make_client(fake).get("INV2-ST")

    assert (invoice.status, invoice.due_amount) == (status, due)


def test_shared_invoice_is_chased_and_paid_external_counts_as_paid():
    fake = FakePayPal()
    shared = invoice_body(invoice_id="INV2-SH", status="SHARED")
    fake.route("GET", f"{INVOICES_PATH}/INV2-SH", (200, shared))
    paid = invoice_body(invoice_id="INV2-PE", status="PAID_EXTERNAL", payment_date="2026-11-20")
    fake.route("GET", f"{INVOICES_PATH}/INV2-PE", (200, paid))
    client = make_client(fake)

    shared_invoice = client.get("INV2-SH")
    assert shared_invoice.is_open
    assert shared_invoice.days_overdue(date(2026, 12, 11)) == 10  # due 2026-12-01

    paid_external = client.get("INV2-PE")
    assert not paid_external.is_open
    assert paid_external.paid_at is not None
    assert paid_external.paid_at.date() == date(2026, 11, 20)


def test_paid_at_is_the_local_day_of_a_real_instant(eastern_daylight_time, store):
    """21:00 EDT on the due date is 01:00Z the next day: paid on time."""
    fake = FakePayPal()
    stamped = invoice_body(
        invoice_id="INV2-T1", status="MARKED_AS_PAID", due_value="0.00",
        payment_date="2026-10-16T01:00:00Z",
    )
    fallback = invoice_body(invoice_id="INV2-T2", status="PAID", due_value="0.00")
    fallback["detail"]["metadata"]["last_update_time"] = "2026-10-16T01:00:00Z"
    date_only = invoice_body(
        invoice_id="INV2-T3", status="PAID", due_value="0.00", payment_date="2026-10-15"
    )
    for body in (stamped, fallback, date_only):
        body["detail"]["payment_term"]["due_date"] = "2026-10-15"
        fake.route("GET", f"{INVOICES_PATH}/{body['id']}", (200, body))
    client = make_client(fake)

    invoices = [client.get(body["id"]) for body in (stamped, fallback, date_only)]

    assert [inv.paid_at.date() for inv in invoices] == [date(2026, 10, 15)] * 3
    assert invoices[0].paid_at == datetime(2026, 10, 16, 1, tzinfo=timezone.utc)  # same instant
    assert invoices[2].paid_at == datetime(2026, 10, 15, tzinfo=timezone.utc)  # date-only kept
    store.upsert_invoices(invoices)
    (acme,) = store.client_stats(date(2026, 10, 20))
    assert (acme.late_ratio, acme.avg_days_late) == (0.0, 0.0)


@pytest.mark.parametrize("currency", ["HUF", "JPY", "TWD"])
def test_zero_decimal_currencies_are_sent_as_whole_amounts(currency):
    fake = FakePayPal()
    created = invoice_body(invoice_id="INV2-ZD", currency=currency, value="10000")
    fake.route("POST", INVOICES_PATH, (201, created))
    sent = invoice_body(
        invoice_id="INV2-ZD", status="SENT", currency=currency, value="10000", due_value="10000"
    )
    fake.route("GET", f"{INVOICES_PATH}/INV2-ZD", (200, sent))
    fake.route("POST", f"{INVOICES_PATH}/INV2-ZD/payments", (200, {"payment_id": "EXTR-1"}))
    client = make_client(fake)
    item = InvoiceItem(name="Consulting", quantity="2", unit_amount="5000")

    client.create_draft(make_draft(number="0101", currency=currency, items=[item]))
    due = client.get("INV2-ZD").due_amount  # stored with two decimals: "10000.00"
    client.record_payment("INV2-ZD", due)

    create_body = payload(fake.requests_to(INVOICES_PATH)[0])
    assert create_body["items"][0]["unit_amount"] == {"currency_code": currency, "value": "5000"}
    pay_body = payload(fake.requests_to(f"{INVOICES_PATH}/INV2-ZD/payments")[0])
    assert pay_body["amount"] == {"currency_code": currency, "value": "10000"}


def test_fractional_zero_decimal_amount_is_refused_not_rounded():
    fake = FakePayPal()
    sent = invoice_body(invoice_id="INV2-JP", status="SENT", currency="JPY", value="5000")
    fake.route("GET", f"{INVOICES_PATH}/INV2-JP", (200, sent))
    client = make_client(fake)
    item = InvoiceItem(name="Consulting", unit_amount="5000.50")

    with pytest.raises(PayPalError) as exc_info:
        client.create_draft(make_draft(currency="JPY", items=[item]))
    assert (exc_info.value.name, exc_info.value.status_code) == ("INVALID_AMOUNT", 422)
    assert exc_info.value.message == "JPY amounts must be whole numbers (no decimals); got 5,000.50 JPY"
    assert fake.requests == []  # refused before any call, even the number

    with pytest.raises(PayPalError) as exc_info:
        client.record_payment("INV2-JP", "99.50")
    assert exc_info.value.status_code == 422
    assert fake.requests_to(f"{INVOICES_PATH}/INV2-JP/payments") == []


def test_network_errors_become_paypal_errors():
    def explode(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    client = SandboxPayPal(
        CLIENT_ID, CLIENT_SECRET, API_BASE, transport=httpx.MockTransport(explode)
    )
    with pytest.raises(PayPalError) as excinfo:
        client.get("INV2-X")
    assert excinfo.value.name == "NETWORK_ERROR"
    assert excinfo.value.status_code == 502


def test_cancel_omits_empty_subject_and_note():
    fake = FakePayPal()
    fake.route("POST", f"{INVOICES_PATH}/INV2-C/cancel", (204, None))
    client = make_client(fake)

    assert client.cancel("INV2-C") is None

    cancel_request = fake.requests_to(f"{INVOICES_PATH}/INV2-C/cancel")[0]
    assert payload(cancel_request) == {"send_to_recipient": True}


def test_delete_draft_issues_delete_and_accepts_204():
    fake = FakePayPal()
    fake.route("DELETE", f"{INVOICES_PATH}/INV2-D", (204, None))
    client = make_client(fake)

    assert client.delete_draft("INV2-D") is None

    requests = fake.requests_to(f"{INVOICES_PATH}/INV2-D")
    assert len(requests) == 1
    assert requests[0].method == "DELETE"
