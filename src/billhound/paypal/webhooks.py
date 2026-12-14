"""PayPal webhooks: the six Invoicing events, how a delivery is checked, and
what Billhound does with one.

Every delivery, real or simulated, takes one path (WebhookReceiver.receive):

1. Verify it through the gateway. In sandbox mode PayPal's own postback API
   (POST /v1/notifications/verify-webhook-signature) vouches for it; in PayPal
   simulator mode only events this process's simulator signed count. An
   unverified delivery gets a 400 and changes nothing.
2. Dedupe on the event id. PayPal redelivers an event up to 25 times over
   3 days until it gets a 2xx, so a repeat is acknowledged and skipped.
3. Re-fetch the invoice through the gateway and update the cache. The event
   only says which invoice moved: a late redelivery must never roll an
   invoice back to the state its payload describes.
4. Log one activity row and record the event; its sequence number is what
   the UI polls (GET /api/status) to refresh and flash the row.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from ..core.models import Invoice, STATUS_REFUNDED, fmt_money, money
from .base import PayPalError

log = logging.getLogger("billhound.webhooks")

#: Where PayPal (and `billhound webhooks register`) sends deliveries.
WEBHOOK_PATH = "/webhooks/paypal"

EVENT_CANCELLED = "INVOICING.INVOICE.CANCELLED"
EVENT_CREATED = "INVOICING.INVOICE.CREATED"
EVENT_PAID = "INVOICING.INVOICE.PAID"
EVENT_REFUNDED = "INVOICING.INVOICE.REFUNDED"
EVENT_SCHEDULED = "INVOICING.INVOICE.SCHEDULED"
EVENT_UPDATED = "INVOICING.INVOICE.UPDATED"

#: The Invoicing events PayPal documents (developer.paypal.com/api/rest/webhooks/
#: event-names/). There is no "sent" event. PAID covers "paid, partially paid,
#: or payment is made and is pending".
INVOICE_EVENT_TYPES = (
    EVENT_CANCELLED,
    EVENT_CREATED,
    EVENT_PAID,
    EVENT_REFUNDED,
    EVENT_SCHEDULED,
    EVENT_UPDATED,
)

#: Money moved or the invoice closed: any pending reminder draft is now wrong.
SETTLING_EVENTS = frozenset({EVENT_PAID, EVENT_CANCELLED, EVENT_REFUNDED})

#: An invoice event is a few KB; refuse anything far bigger unread.
MAX_BODY_BYTES = 512 * 1024

# Headers PayPal sends with every delivery (matched case-insensitively).
TRANSMISSION_ID = "PAYPAL-TRANSMISSION-ID"
TRANSMISSION_TIME = "PAYPAL-TRANSMISSION-TIME"
TRANSMISSION_SIG = "PAYPAL-TRANSMISSION-SIG"
CERT_URL = "PAYPAL-CERT-URL"
AUTH_ALGO = "PAYPAL-AUTH-ALGO"
#: The built-in simulator's signature, in place of PayPal's RSA one.
SIMULATOR_MARKER = "X-Billhound-Simulator"

#: verify-webhook-signature request field -> (delivery header, PayPal's maxLength).
_SIGNATURE_FIELDS = {
    "auth_algo": (AUTH_ALGO, 100),
    "cert_url": (CERT_URL, 500),
    "transmission_id": (TRANSMISSION_ID, 50),
    "transmission_sig": (TRANSMISSION_SIG, 500),
    "transmission_time": (TRANSMISSION_TIME, 100),
}

_SIMULATED_SUMMARY = {
    EVENT_CANCELLED: "was cancelled",
    EVENT_CREATED: "was created",
    EVENT_PAID: "received a payment",
    EVENT_REFUNDED: "was refunded",
    EVENT_SCHEDULED: "was scheduled",
    EVENT_UPDATED: "was updated",
}


# ----------------------------------------------------------------- helpers --
def header(headers: Mapping[str, str], name: str) -> str:
    """Case-insensitive header lookup, stripped ("" when absent). Works on a
    plain dict and on Starlette's Headers alike."""
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return str(value).strip()
    return ""


def signature_fields(headers: Mapping[str, str]) -> tuple[dict[str, str], str]:
    """The verify-webhook-signature fields carried by a delivery's headers.

    Returns (fields, "") or ({}, why not): a delivery missing one, or with
    one longer than PayPal's schema allows, is refused without asking PayPal.
    """
    fields: dict[str, str] = {}
    for field, (name, limit) in _SIGNATURE_FIELDS.items():
        value = header(headers, name)
        if not value:
            return {}, f"the delivery has no {name} header (not sent by PayPal?)"
        if len(value) > limit:
            return {}, f"the {name} header is longer than PayPal sends"
        fields[field] = value
    if not fields["cert_url"].lower().startswith("https://"):
        return {}, f"the {CERT_URL} header is not an https URL"
    return fields, ""


def event_invoice_id(event: Mapping[str, Any]) -> str:
    """The invoice an Invoicing event is about ("" when it names none).

    v2 events carry ``resource.invoice``; older resource versions put the
    invoice itself in ``resource``. Either way only the id is trusted.
    """
    resource = event.get("resource")
    if not isinstance(resource, dict):
        return ""
    invoice = resource.get("invoice")
    target = invoice if isinstance(invoice, dict) else resource
    value = target.get("id")
    if isinstance(value, str) and 0 < len(value.strip()) <= 128:
        return value.strip()
    return ""


def _rfc3339(at: datetime) -> str:
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return at.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def invoice_resource(invoice: Invoice) -> dict:
    """``invoice`` shaped the way PayPal's Invoicing v2 API returns one (the
    fields Billhound reads), so a simulated event carries PayPal's resource."""

    def amount(value: str) -> dict:
        return {"currency_code": invoice.currency, "value": value}

    metadata: dict[str, str] = {}
    if invoice.created_at:
        metadata["create_time"] = _rfc3339(invoice.created_at)
    if invoice.pay_link:
        metadata["recipient_view_url"] = invoice.pay_link
    if invoice.merchant_link:
        metadata["invoicer_view_url"] = invoice.merchant_link
    detail: dict[str, Any] = {
        "invoice_number": invoice.number,
        "currency_code": invoice.currency,
        "invoice_date": invoice.issue_date.isoformat(),
        "note": invoice.note,
        "metadata": metadata,
    }
    if invoice.due_date:
        detail["payment_term"] = {"due_date": invoice.due_date.isoformat()}
    resource: dict[str, Any] = {
        "id": invoice.id,
        "status": invoice.status,
        "detail": detail,
        "primary_recipients": [
            {"billing_info": {"business_name": invoice.client_name, "email_address": invoice.client_email}}
        ],
        "items": [
            {"name": item.name, "quantity": item.quantity, "unit_amount": amount(item.unit_amount)}
            for item in invoice.items
        ],
        "amount": amount(invoice.total),
        "due_amount": amount(invoice.due_amount),
    }
    paid = max(money(invoice.total) - money(invoice.due_amount), Decimal("0"))
    if paid > 0 and invoice.status != STATUS_REFUNDED:
        payments: dict[str, Any] = {"paid_amount": amount(fmt_money(paid))}
        if invoice.paid_at:
            payments["transactions"] = [
                {"payment_date": invoice.paid_at.date().isoformat(), "amount": amount(fmt_money(paid))}
            ]
        resource["payments"] = payments
    if invoice.status == STATUS_REFUNDED:
        resource["refunds"] = {"refund_amount": amount(invoice.total)}
    return resource


def simulator_signature(key: bytes, transmission_id: str, transmission_time: str, body: bytes) -> str:
    """HMAC-SHA256 over what PayPal signs (transmission id and time, then the
    body), under a key that never leaves the simulator's process."""
    message = f"{transmission_id}|{transmission_time}|".encode("utf-8") + body
    return base64.b64encode(hmac.new(key, message, hashlib.sha256).digest()).decode("ascii")


def simulator_delivery(
    key: bytes, event_type: str, invoice: Invoice, *, at: datetime
) -> tuple[dict[str, str], bytes]:
    """One simulated delivery: PayPal's event shape, PayPal's transmission
    headers, and the simulator's marker where PayPal's RSA signature goes."""
    event_id = f"WH-SIM-{secrets.token_hex(10).upper()}"
    event = {
        "id": event_id,
        "event_version": "1.0",
        "create_time": _rfc3339(at),
        "resource_type": "invoices",
        "resource_version": "2.0",
        "event_type": event_type,
        "summary": f"Simulated: invoice {invoice.number} {_SIMULATED_SUMMARY[event_type]}",
        "resource": {"invoice": invoice_resource(invoice)},
        "links": [
            {
                "href": f"https://demo.billhound.invalid/v1/notifications/webhooks-events/{event_id}",
                "rel": "self",
                "method": "GET",
            }
        ],
    }
    body = json.dumps(event).encode("utf-8")
    transmission_id = str(uuid.uuid4())
    transmission_time = _rfc3339(datetime.now(timezone.utc))
    headers = {
        "Content-Type": "application/json",
        TRANSMISSION_ID: transmission_id,
        TRANSMISSION_TIME: transmission_time,
        SIMULATOR_MARKER: simulator_signature(key, transmission_id, transmission_time, body),
    }
    return headers, body


# ---------------------------------------------------------------- receiver --
@dataclass(frozen=True)
class WebhookOutcome:
    """What POST /webhooks/paypal answers. PayPal redelivers on anything but a
    2xx, so a 2xx means "done with this event" and nothing else does."""

    status_code: int
    body: dict


def _refuse(status: int, name: str, message: str) -> WebhookOutcome:
    # The app's one error envelope (see api._error_body).
    return WebhookOutcome(status, {"error": name, "message": message, "status_code": status, "debug_id": ""})


class WebhookReceiver:
    """The one path every webhook delivery takes (see the module docstring).

    ``state`` is the app's AppState. Its gateway, store and chase_lock are
    read on each delivery, so a swapped gateway (tests) is picked up.
    """

    def __init__(self, state: Any) -> None:
        self._state = state

    def receive(self, headers: Mapping[str, str], body: bytes) -> WebhookOutcome:
        state = self._state
        if len(body) > MAX_BODY_BYTES:
            return _refuse(413, "PAYLOAD_TOO_LARGE", f"a webhook event is at most {MAX_BODY_BYTES // 1024} KB")
        try:
            event = json.loads(body)
        except ValueError:  # includes a body that is not UTF-8
            return _refuse(400, "INVALID_JSON", "the body is not JSON")
        if not isinstance(event, dict):
            return _refuse(400, "INVALID_EVENT", "the body is not a webhook event")

        gateway = state.gateway
        try:
            check = gateway.verify_webhook(headers, body)
        except PayPalError as exc:
            # Not a verdict: answer non-2xx so PayPal redelivers later.
            log.warning(
                "billhound: webhook not verified yet: PayPal's verification call failed (%s, HTTP %s)",
                exc.name, exc.status_code,
            )
            return _refuse(
                503,
                "VERIFICATION_UNAVAILABLE",
                f"could not verify this event with PayPal right now ({exc.name}); it will be redelivered",
            )
        if not check.verified:
            log.warning("billhound: webhook rejected (%s check): %s", check.method, check.reason)
            return _refuse(400, "WEBHOOK_NOT_VERIFIED", check.reason)

        event_id = event.get("id")
        event_type = event.get("event_type")
        if not (isinstance(event_id, str) and event_id.strip() and len(event_id) <= 255):
            return _refuse(400, "INVALID_EVENT", "the event has no id")
        if not (isinstance(event_type, str) and event_type.strip() and len(event_type) <= 100):
            return _refuse(400, "INVALID_EVENT", "the event has no event_type")
        event_id, event_type = event_id.strip(), event_type.strip()
        source = check.method  # "paypal" | "simulator"

        # Under chase_lock: dedupe-then-apply is atomic, and the draft pruning
        # below can never land between a reminder's policy check and its send.
        with state.chase_lock:
            store = state.store
            if store.webhook_seen(event_id):
                return WebhookOutcome(200, {"status": "duplicate", "event_id": event_id})
            if event_type not in INVOICE_EVENT_TYPES:
                return self._ignore(event_id, event_type, "", source, f"{event_type} is not an Invoicing event")
            invoice_id = event_invoice_id(event)
            if not invoice_id:
                return self._ignore(event_id, event_type, "", source, "the event names no invoice")
            try:
                invoice = gateway.get(invoice_id)  # PayPal's word now, not the payload's
            except PayPalError as exc:
                if exc.status_code == 404:
                    return self._ignore(
                        event_id, event_type, invoice_id, source, f"invoice {invoice_id} is not in this account"
                    )
                log.warning(
                    "billhound: webhook %s for %s not applied yet: fetching the invoice failed (%s, HTTP %s)",
                    event_type, invoice_id, exc.name, exc.status_code,
                )
                return _refuse(
                    503,
                    "INVOICE_UNAVAILABLE",
                    f"could not fetch invoice {invoice_id} right now ({exc.name}); it will be redelivered",
                )
            store.upsert_invoices([invoice])
            # PayPal has no "overdue" status (it is derived from the due date and
            # the balance), so log how late the invoice is too: the activity row
            # then names its status the way the invoice grid does.
            days_overdue = invoice.days_overdue(state.clock.today())
            if event_type in SETTLING_EVENTS:
                # As after a recorded payment: the next queue load redrafts
                # what is still due, or stops chasing a settled invoice.
                store.prune_pending_reminders(invoice.id)
            seq = store.record_webhook(
                event_id,
                event_type,
                invoice_id=invoice.id,
                source=source,
                outcome="applied",
                detail={"number": invoice.number, "status": invoice.status, "days_overdue": days_overdue},
            )
            store.log_event(
                "webhook.received",
                {
                    "event_type": event_type,
                    "event_id": event_id,
                    "id": invoice.id,
                    "number": invoice.number,
                    "status": invoice.status,
                    "days_overdue": days_overdue,
                    "simulated": source == "simulator",
                },
                actor="webhook",
            )
        return WebhookOutcome(
            200,
            {
                "status": "applied",
                "seq": seq,
                "event_id": event_id,
                "event_type": event_type,
                "invoice_id": invoice.id,
                "invoice_status": invoice.status,
                "simulated": source == "simulator",
            },
        )

    def _ignore(self, event_id: str, event_type: str, invoice_id: str, source: str, reason: str) -> WebhookOutcome:
        """A genuine event with nothing to apply: remember it (a redelivery is
        then a duplicate) and answer 200, or PayPal would retry for 3 days."""
        self._state.store.record_webhook(
            event_id, event_type, invoice_id=invoice_id, source=source, outcome="ignored", detail={"reason": reason}
        )
        return WebhookOutcome(200, {"status": "ignored", "event_id": event_id, "reason": reason})

    def status(self) -> dict:
        """For /api/status: one indexed read, never a PayPal call."""
        state = self._state
        latest = state.store.latest_webhook()
        return {
            "endpoint": WEBHOOK_PATH,
            "verification": getattr(state.gateway, "webhook_verification", "unsupported"),
            "seq": latest["seq"] if latest else 0,
            "last_event_type": latest["event_type"] if latest else None,
            "last_received_at": latest["received_at"] if latest else None,
        }
