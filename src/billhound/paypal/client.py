"""Real PayPal Invoicing v2 client (sandbox-only).

Implements :class:`~billhound.paypal.base.PayPalGateway` against the REST API
at ``https://api-m.sandbox.paypal.com``:

- OAuth2 client-credentials tokens are fetched lazily, cached in-process until
  60 seconds before ``expires_in`` elapses, and refreshed exactly once (with a
  single replay of the failed call) when any API call returns 401.
- Every PayPal payload is normalized into :class:`~billhound.core.models.Invoice`
  by :meth:`SandboxPayPal._to_invoice`, which never raises on missing or
  malformed fields — sparse list payloads and full GET payloads both degrade
  to safe defaults ("", ``None``, ``"0.00"``) because the whole UI feeds off it.
- A 2xx reply that holds no invoice (an HTML page, an empty 200) raises
  ``GATEWAY_ERROR`` instead of becoming a phantom invoice or an empty book.
- Any non-2xx response raises :class:`~billhound.paypal.base.PayPalError`
  carrying PayPal's ``name``/``message``/``debug_id`` (both the standard REST
  error shape and the OAuth ``error``/``error_description`` shape are parsed).

Webhooks: :meth:`SandboxPayPal.verify_webhook` asks PayPal's postback API
whether a delivery is genuine, and :meth:`SandboxPayPal.create_webhook` /
:meth:`SandboxPayPal.list_webhooks` back ``billhound webhooks register|list``.

Construction performs no network I/O; a custom ``transport`` (e.g.
``httpx.MockTransport``) can be injected for tests.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Optional
from urllib.parse import quote

import httpx

from ..core.models import (
    Invoice,
    InvoiceDraftInput,
    InvoiceItem,
    SETTLED_STATUSES,
    STATUS_CANCELLED,
    STATUS_MARKED_AS_PAID,
    STATUS_PAID,
    STATUS_REFUNDED,
    STATUS_SENT,
    fmt_money,
    money,
    money_text,
)
from .base import PayPalError, PayPalGateway, WebhookVerification
from .webhooks import signature_fields

_TOKEN_PATH = "/v1/oauth2/token"
_INVOICES_PATH = "/v2/invoicing/invoices"
_GENERATE_NUMBER_PATH = "/v2/invoicing/generate-next-invoice-number"
_WEBHOOKS_PATH = "/v1/notifications/webhooks"
_VERIFY_WEBHOOK_PATH = "/v1/notifications/verify-webhook-signature"

#: Seconds subtracted from ``expires_in`` so we refresh before PayPal expires us.
_TOKEN_EXPIRY_MARGIN = 60.0

#: PayPal's fixed NET_<n> payment-term enum values; any other term length must
#: be expressed as an explicit due date (there is no NET_14, for example).
_NET_TERM_TYPES = {
    10: "NET_10",
    15: "NET_15",
    30: "NET_30",
    45: "NET_45",
    60: "NET_60",
    90: "NET_90",
}

#: Term applied when a draft specifies neither due_date nor term_days
#: (mirrors MockPayPal's 30-day default).
_DEFAULT_TERM_TYPE = "NET_30"

#: Hard cap on pagination so a misbehaving API can never loop us forever.
_MAX_LIST_PAGES = 10
_LIST_PAGE_SIZE = 100

#: Top-level keys a full-replacement invoice PUT must carry: the definable
#: invoice, never computed/read-only fields (id, status, due_amount, payments).
#: PayPal drops whatever the PUT leaves out, so this includes ``amount`` (its
#: breakdown holds the invoice-level shipping, custom amount and discount) and
#: ``settings``; both are echoed as GET returns them, as PayPal's own update
#: example does.
_DEFINABLE_INVOICE_KEYS = (
    "detail",
    "invoicer",
    "primary_recipients",
    "additional_recipients",
    "items",
    "configuration",
    "amount",
    "settings",
)

#: Read-only members of ``detail`` that a PUT must not echo back.
_READONLY_DETAIL_KEYS = ("metadata", "viewed_by_recipient", "group_draft", "archived")

#: PayPal caps ``detail.note`` at 4000 characters.
_NOTE_MAX_CHARS = 4000

#: Sits between Chase's message (above) and the merchant's own note (below).
_NOTE_SEPARATOR = "\n\n———\n"

#: Currencies PayPal accepts only as whole amounts (its currency-codes
#: reference: no decimals, and a decimal amount is an error).
_ZERO_DECIMAL_CURRENCIES = frozenset({"HUF", "JPY", "TWD"})

#: PayPal statuses Billhound's model has no constant for, mapped to the nearest
#: one so the store, the chase policy and the UI treat them correctly.
_STATUS_ALIASES = {
    "SHARED": STATUS_SENT,  # shared by link instead of sent: open and payable
    "PAID_EXTERNAL": STATUS_MARKED_AS_PAID,  # paid outside PayPal, set by hand
    "AUTO_CANCELLED": STATUS_CANCELLED,
    "MARKED_AS_REFUNDED": STATUS_REFUNDED,
    "REFUNDED_EXTERNAL": STATUS_REFUNDED,
}

#: Statuses with nothing left to pay when a payload has no due or paid amount.
#: PARTIALLY_REFUNDED keeps its own name (the UI shows it as refunded).
_NOTHING_DUE_STATUSES = SETTLED_STATUSES | {"PARTIALLY_REFUNDED"}


# ---------------------------------------------------------------- utilities --
def _as_dict(value: Any) -> dict:
    """Return ``value`` if it is a dict, else an empty dict (never raises)."""
    return value if isinstance(value, dict) else {}


def _money_or(value: Any, default: str = "0.00") -> str:
    """Format ``value`` as a money string, falling back to ``default`` on junk."""
    if value is None:
        return default
    try:
        return fmt_money(value)
    except ValueError:
        return default


def _parse_date(value: Any) -> Optional[date]:
    """Parse a ``yyyy-MM-dd`` (or ISO datetime) string into a date, else None."""
    if not value:
        return None
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        return None


def _parse_datetime(value: Any) -> Optional[datetime]:
    """Parse an ISO timestamp into a tz-aware datetime, else None.

    PayPal mixes full timestamps (``2026-11-01T10:00:00Z``) with date-only
    strings (``payment_date`` is ``yyyy-MM-dd``); date-only input becomes
    midnight UTC, and naive timestamps are assumed UTC.
    """
    if not value:
        return None
    text = str(value).strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        day = _parse_date(text)
        if day is None:
            return None
        return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_paid_at(value: Any) -> Optional[datetime]:
    """Parse a payment time so that ``.date()`` is the local day it was paid on.

    The store compares that day with local due and issue dates and the Clock's
    local "today". A date-only ``payment_date`` (PayPal's format) already names
    the day and keeps it, as midnight UTC like :func:`_parse_datetime`. A full
    timestamp, such as the ``last_update_time`` fallback, is a real instant and
    moves to the local zone: a payment at 21:00 EDT on the due date (01:00Z the
    next day) was on time.
    """
    paid_at = _parse_datetime(value)
    if paid_at is None:
        return None
    try:
        date.fromisoformat(str(value).strip())
    except ValueError:
        return paid_at.astimezone()
    return paid_at


def _safe_quantity(value: Any) -> str:
    """Coerce a PayPal quantity to a positive numeric string ("1" on junk)."""
    text = str(value).strip() if value is not None else ""
    if not text:
        return "1"
    try:
        return text if Decimal(text) > 0 else "1"
    except (InvalidOperation, ValueError):
        return "1"


def _paypal_amount(value: str, currency: str) -> str:
    """Format a money amount the way PayPal accepts it for ``currency``.

    Billhound keeps two decimals everywhere; HUF, JPY and TWD go out as whole
    numbers. A fractional amount in one of those raises a 422 ``PayPalError``
    instead of being rounded. Junk raises ``ValueError``, like :func:`money`.
    """
    amount = money(value)
    code = currency.upper()
    if code not in _ZERO_DECIMAL_CURRENCIES:
        return fmt_money(amount)
    if amount != amount.to_integral_value():
        raise PayPalError(
            f"{code} amounts must be whole numbers (no decimals); got {money_text(amount, code)}",
            name="INVALID_AMOUNT",
            status_code=422,
        )
    return f"{amount:.0f}"


def _merge_note(current: str, message: str) -> str:
    """Return the ``detail.note`` that carries ``message`` exactly once.

    Chase's message goes on top and the merchant's own note stays below
    :data:`_NOTE_SEPARATOR`. Text above an existing separator is an earlier
    Billhound reminder and is replaced, so neither a retried remind (PayPal's
    daily cap makes those routine) nor a later one stacks copies. The
    merchant's note is never cut to make room: the message is shortened
    instead, and left out when nothing fits.
    """
    message = message[:_NOTE_MAX_CHARS]
    if current == message:
        return current
    merchant = current.split(_NOTE_SEPARATOR, 1)[-1]
    if not merchant:
        return message
    room = _NOTE_MAX_CHARS - len(_NOTE_SEPARATOR) - len(merchant)
    if room <= 0:
        return current
    if len(message) > room:
        message = message[: room - 1] + "…"
    return f"{message}{_NOTE_SEPARATOR}{merchant}"


class SandboxPayPal(PayPalGateway):
    """PayPal Invoicing v2 gateway bound to one sandbox REST app.

    Args:
        client_id: Sandbox REST app client id.
        client_secret: Sandbox REST app secret.
        api_base: API origin, e.g. ``https://api-m.sandbox.paypal.com``.
        transport: Optional ``httpx`` transport override (tests inject
            ``httpx.MockTransport`` here); ``None`` uses the default transport.
        webhook_id: The id PayPal gave this app's webhook (PAYPAL_WEBHOOK_ID);
            without it no delivery can be verified.

    No network request is made until the first gateway method is called.
    """

    mode = "sandbox"

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        api_base: str,
        transport: Optional[httpx.BaseTransport] = None,
        *,
        webhook_id: str = "",
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._webhook_id = webhook_id
        self._http = httpx.Client(
            base_url=api_base.rstrip("/"),
            timeout=httpx.Timeout(30, connect=10),
            transport=transport,
        )
        self._lock = threading.Lock()
        self._access_token: str = ""
        self._token_expires_at: float = 0.0  # time.monotonic() deadline

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._http.close()

    @property
    def webhook_verification(self) -> str:
        return "paypal" if self._webhook_id else "unconfigured"

    # ---------------------------------------------------------------- OAuth --
    def _bearer_token(self, *, force_refresh: bool = False) -> str:
        """Return a cached access token, fetching/refreshing when needed."""
        with self._lock:
            if (
                not force_refresh
                and self._access_token
                and time.monotonic() < self._token_expires_at
            ):
                return self._access_token
            return self._fetch_token_locked()

    def _fetch_token_locked(self) -> str:
        """Fetch a fresh client-credentials token (caller holds ``self._lock``)."""
        try:
            response = self._http.post(
                _TOKEN_PATH,
                data={"grant_type": "client_credentials"},
                auth=(self._client_id, self._client_secret),
                headers={"Accept": "application/json"},
            )
        except httpx.HTTPError as exc:
            raise PayPalError(
                f"could not reach PayPal to authenticate: {exc}",
                name="NETWORK_ERROR",
                status_code=502,
            ) from exc
        if response.status_code != 200:
            error = self._error_from(response)
            if error.name == "invalid_client":
                error.message += (
                    " (check PAYPAL_CLIENT_ID/PAYPAL_CLIENT_SECRET and that they"
                    " are SANDBOX app credentials for this API base)"
                )
            raise error
        body = self._json_body(response)
        token = body.get("access_token")
        if not token:
            raise PayPalError(
                "OAuth response did not include an access_token",
                name="AUTHENTICATION_FAILURE",
                status_code=response.status_code,
            )
        try:
            expires_in = float(body.get("expires_in") or 0)
        except (TypeError, ValueError):
            expires_in = 0.0
        self._access_token = str(token)
        self._token_expires_at = time.monotonic() + max(
            expires_in - _TOKEN_EXPIRY_MARGIN, 0.0
        )
        return self._access_token

    # ------------------------------------------------------------- plumbing --
    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict] = None,
        json_body: Optional[dict] = None,
        content: Optional[bytes] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> httpx.Response:
        """Issue one authenticated API call.

        ``content`` sends a pre-serialized body as is (with ``headers``
        naming its type) in place of ``json_body``. On a 401 the cached token
        is discarded, refreshed once, and the call is replayed exactly once;
        any remaining non-2xx raises ``PayPalError``.
        """
        token = self._bearer_token()
        request_headers = {"Authorization": f"Bearer {token}"}
        if headers:
            request_headers.update(headers)
        try:
            response = self._http.request(
                method, path, params=params, json=json_body, content=content,
                headers=request_headers,
            )
            if response.status_code == 401:
                request_headers["Authorization"] = (
                    f"Bearer {self._bearer_token(force_refresh=True)}"
                )
                response = self._http.request(
                    method, path, params=params, json=json_body, content=content,
                    headers=request_headers,
                )
        except httpx.HTTPError as exc:
            raise PayPalError(
                f"could not reach PayPal: {exc}",
                name="NETWORK_ERROR",
                status_code=502,
            ) from exc
        if not 200 <= response.status_code < 300:
            raise self._error_from(response)
        return response

    @staticmethod
    def _json_body(response: httpx.Response) -> dict:
        """Parse a response body as a JSON object; anything else becomes {}."""
        try:
            body = response.json()
        except ValueError:
            return {}
        return _as_dict(body)

    @staticmethod
    def _unusable_reply(response: httpx.Response, expected: str) -> PayPalError:
        """``GATEWAY_ERROR`` for a 2xx reply that does not hold ``expected``.

        An HTML page or an empty 200 (from PayPal or a proxy in between) must
        surface as an error, never as a phantom invoice or an emptied book.
        """
        snippet = response.text[:200].strip() or "empty body"
        return PayPalError(
            f"PayPal returned HTTP {response.status_code} without {expected}: {snippet}",
            name="GATEWAY_ERROR",
            status_code=502,
        )

    def _invoice_body(self, response: httpx.Response) -> dict:
        """The invoice object in a 2xx reply; raises when it holds none."""
        body = self._json_body(response)
        if not body.get("id"):
            raise self._unusable_reply(response, "an invoice")
        return body

    @staticmethod
    def _error_from(response: httpx.Response) -> PayPalError:
        """Map a non-2xx response to a normalized :class:`PayPalError`.

        Understands both PayPal error shapes — the standard REST one
        (``name``/``message``/``details``/``debug_id``) and the OAuth one
        (``error``/``error_description``) — and degrades to a text snippet
        when the body is not JSON.
        """
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            snippet = response.text[:200].strip() or "empty body"
            return PayPalError(
                f"PayPal returned HTTP {response.status_code}: {snippet}",
                name="GATEWAY_ERROR",
                status_code=response.status_code,
            )
        message = str(
            body.get("message")
            or body.get("error_description")
            or f"PayPal returned HTTP {response.status_code}"
        )
        details = body.get("details")
        if isinstance(details, list) and details and isinstance(details[0], dict):
            issue = details[0].get("issue")
            description = details[0].get("description")
            extra = ": ".join(str(part) for part in (issue, description) if part)
            if extra:
                message = f"{message} ({extra})"
        return PayPalError(
            message,
            name=str(body.get("name") or body.get("error") or "GATEWAY_ERROR"),
            status_code=response.status_code,
            debug_id=str(body.get("debug_id") or ""),
        )

    @staticmethod
    def _invoice_path(invoice_id: str, suffix: str = "") -> str:
        """Build ``/v2/invoicing/invoices/{id}[/suffix]`` with a quoted id."""
        return f"{_INVOICES_PATH}/{quote(str(invoice_id), safe='')}{suffix}"

    # ----------------------------------------------------------- normalizer --
    @staticmethod
    def _to_invoice(data: dict) -> Invoice:
        """Normalize any PayPal invoice payload (full GET or sparse list item).

        Never raises on absent or malformed fields: every field degrades to a
        safe default so one odd invoice cannot take the dashboard down.
        PayPal statuses outside the model map to the nearest ``STATUS_*``
        constant (:data:`_STATUS_ALIASES`).
        """
        data = _as_dict(data)
        detail = _as_dict(data.get("detail"))
        metadata = _as_dict(detail.get("metadata"))
        amount = _as_dict(data.get("amount"))
        payments = _as_dict(data.get("payments"))
        raw_status = str(data.get("status") or "")
        status = _STATUS_ALIASES.get(raw_status, raw_status)

        total = _money_or(amount.get("value"))
        due_raw = _as_dict(data.get("due_amount"))
        paid_raw = _as_dict(payments.get("paid_amount"))
        if due_raw.get("value") is not None:
            due_amount = _money_or(due_raw.get("value"))
        elif paid_raw.get("value") is not None:
            try:
                remaining = money(total) - money(paid_raw.get("value"))
                due_amount = fmt_money(max(remaining, Decimal("0")))
            except ValueError:
                due_amount = total
        elif status in _NOTHING_DUE_STATUSES:
            due_amount = "0.00"
        else:
            due_amount = total

        recipients = data.get("primary_recipients")
        billing = {}
        if isinstance(recipients, list) and recipients:
            billing = _as_dict(_as_dict(recipients[0]).get("billing_info"))
        client_email = str(billing.get("email_address") or "")
        name_obj = _as_dict(billing.get("name"))
        person = " ".join(
            str(part)
            for part in (name_obj.get("given_name"), name_obj.get("surname"))
            if part
        )
        client_name = str(
            billing.get("business_name")
            or person
            or (client_email.split("@", 1)[0] if client_email else "")
        )

        items: list[InvoiceItem] = []
        raw_items = data.get("items")
        if isinstance(raw_items, list):
            for raw in raw_items:
                raw = _as_dict(raw)
                if not raw:
                    continue
                unit = _as_dict(raw.get("unit_amount"))
                try:
                    items.append(
                        InvoiceItem(
                            name=str(raw.get("name") or ""),
                            quantity=_safe_quantity(raw.get("quantity")),
                            unit_amount=_money_or(unit.get("value")),
                        )
                    )
                except (ValueError, TypeError):
                    continue

        view_url = metadata.get("recipient_view_url")
        pay_link = view_url if isinstance(view_url, str) and view_url else None
        # The invoicer's own view on paypal.com: the UI's "Open in PayPal".
        merchant_url = metadata.get("invoicer_view_url")
        merchant_link = merchant_url if isinstance(merchant_url, str) and merchant_url else None

        paid_at: Optional[datetime] = None
        if status in {STATUS_PAID, STATUS_MARKED_AS_PAID}:
            transactions = payments.get("transactions")
            if isinstance(transactions, list) and transactions:
                paid_at = _parse_paid_at(
                    _as_dict(transactions[-1]).get("payment_date")
                )
            if paid_at is None:
                paid_at = _parse_paid_at(metadata.get("last_update_time"))

        return Invoice(
            id=str(data.get("id") or ""),
            number=str(detail.get("invoice_number") or ""),
            status=status,
            client_name=client_name,
            client_email=client_email,
            currency=str(
                detail.get("currency_code") or amount.get("currency_code") or "USD"
            ),
            total=total,
            due_amount=due_amount,
            issue_date=_parse_date(detail.get("invoice_date")) or date.today(),
            due_date=_parse_date(_as_dict(detail.get("payment_term")).get("due_date")),
            items=items,
            note=str(detail.get("note") or ""),
            pay_link=pay_link,
            merchant_link=merchant_link,
            created_at=_parse_datetime(metadata.get("create_time")),
            paid_at=paid_at,
        )

    # -------------------------------------------------------------- gateway --
    def create_draft(self, draft: InvoiceDraftInput) -> Invoice:
        """Create a DRAFT invoice and return it normalized.

        The invoice number comes from ``draft.number`` or PayPal's
        generate-next-invoice-number endpoint. ``draft.due_date`` maps to a
        ``DUE_ON_DATE_SPECIFIED`` term; ``draft.term_days`` maps to the matching
        ``NET_<n>`` enum value when one exists, otherwise to a computed due date
        (PayPal has no NET_14 and similar). ``invoicer`` is omitted with
        ``configuration.auto_populate_invoicer`` set, PayPal's documented way
        to fill it from the API caller's own account (sending both is a 422).
        Amounts go out in the currency's own precision (see
        :func:`_paypal_amount`), checked before any call is made.
        """
        items = [
            {
                "name": item.name,
                "quantity": str(item.quantity),
                "unit_amount": {
                    "currency_code": draft.currency,
                    "value": _paypal_amount(item.unit_amount, draft.currency),
                },
            }
            for item in draft.items
        ]
        number = draft.number
        if not number:
            response = self._request("POST", _GENERATE_NUMBER_PATH, json_body={})
            number = str(self._json_body(response).get("invoice_number") or "")

        if draft.due_date is not None:
            payment_term: dict[str, str] = {
                "term_type": "DUE_ON_DATE_SPECIFIED",
                "due_date": draft.due_date.isoformat(),
            }
        elif draft.term_days is not None:
            net = _NET_TERM_TYPES.get(draft.term_days)
            if net:
                payment_term = {"term_type": net}
            else:
                due = date.today() + timedelta(days=draft.term_days)
                payment_term = {
                    "term_type": "DUE_ON_DATE_SPECIFIED",
                    "due_date": due.isoformat(),
                }
        else:
            payment_term = {"term_type": _DEFAULT_TERM_TYPE}

        detail: dict[str, Any] = {
            "currency_code": draft.currency,
            "payment_term": payment_term,
        }
        if number:
            detail["invoice_number"] = number
        if draft.note:
            detail["note"] = draft.note
        billing_info: dict[str, str] = {"email_address": draft.client_email}
        if draft.client_name:
            billing_info["business_name"] = draft.client_name
        payload = {
            "detail": detail,
            "configuration": {"auto_populate_invoicer": True},
            "primary_recipients": [{"billing_info": billing_info}],
            "items": items,
        }

        response = self._request(
            "POST",
            _INVOICES_PATH,
            json_body=payload,
            headers={
                # Ask for the full invoice back; fall back to the bare link shape.
                "Prefer": "return=representation",
                # Idempotency: a retried create must not mint a duplicate invoice.
                "PayPal-Request-Id": str(uuid.uuid4()),
            },
        )
        body = self._json_body(response)
        if body.get("id"):
            return self._to_invoice(body)
        # Without return=representation PayPal sends just {rel, href, method}.
        href = body.get("href")
        if not href:
            links = body.get("links")
            if isinstance(links, list) and links:
                href = _as_dict(links[0]).get("href")
        if href:
            invoice_id = str(href).split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
            if invoice_id:
                return self.get(invoice_id)
        raise PayPalError(
            "PayPal created the invoice but returned no id or link",
            name="GATEWAY_ERROR",
            status_code=response.status_code,
        )

    def send(self, invoice_id: str) -> Invoice:
        """Send a DRAFT invoice to its recipient and return the refreshed invoice.

        PayPal answers 200 (sent now) or 202 (accepted/scheduled) with an empty
        or link-only body, so the invoice is always re-fetched afterwards to
        pick up the new status and ``recipient_view_url`` pay link.
        """
        self._request(
            "POST",
            self._invoice_path(invoice_id, "/send"),
            json_body={"send_to_invoicer": False, "send_to_recipient": True},
        )
        return self.get(invoice_id)

    def _write_note_into_invoice(self, invoice_id: str, note: str) -> None:
        """Write Chase's message into the invoice's own ``detail.note``.

        Full-replacement PUT of the invoice's *definable* fields only (PayPal's
        update is not a patch — omitted definable fields would be wiped, so
        every :data:`_DEFINABLE_INVOICE_KEYS` section of a fresh GET is echoed;
        read-only fields are left out). :func:`_merge_note` keeps the
        merchant's own note below the message, and when the invoice already
        carries this message (e.g. a retry after a failed remind) no PUT is
        sent at all. The update email is suppressed (``send_to_recipient=false``)
        because the remind call right after is the notification.
        """
        full = self._invoice_body(self._request("GET", self._invoice_path(invoice_id)))
        detail = dict(_as_dict(full.get("detail")))
        for key in _READONLY_DETAIL_KEYS:
            detail.pop(key, None)
        current = str(detail.get("note") or "")
        merged = _merge_note(current, note)
        if merged == current:
            return
        detail["note"] = merged
        payload: dict[str, Any] = {"detail": detail}
        for key in _DEFINABLE_INVOICE_KEYS:
            if key != "detail" and key in full:
                payload[key] = full[key]
        configuration = _as_dict(payload.get("configuration"))
        if "invoicer" in payload and configuration.get("auto_populate_invoicer"):
            # The GET holds the invoicer PayPal filled in; sending the flag with
            # it is a 422 (INVOICER_NOT_ALLOWED_WHEN_AUTO_POPULATE_ENABLED).
            payload["configuration"] = {
                k: v for k, v in configuration.items() if k != "auto_populate_invoicer"
            }
        self._request(
            "PUT",
            self._invoice_path(invoice_id),
            params={"send_to_recipient": "false", "send_to_invoicer": "false"},
            json_body=payload,
        )

    def remind(self, invoice_id: str, subject: str, note: str) -> None:
        """Deliver a payment reminder carrying Chase's actual message.

        PayPal's remind endpoint sends only its system-default email — custom
        ``subject``/``note`` values in the remind body are documented as "not
        honored". So the drafted message is first written into the invoice
        itself (``detail.note``, see :meth:`_write_note_into_invoice`), where
        the client sees it when the reminder email links them to the invoice;
        the remind call then triggers PayPal's notification. The note update is
        best-effort: if it fails, the nudge still goes out. PayPal documents
        that an "API caller can send only 2 reminders in a day"; a refused
        remind raises ``PayPalError`` (PayPal lists 422 and 429) after the note
        is written, so the caller's retry finds it there and sends no PUT.
        """
        if note:
            try:
                self._write_note_into_invoice(invoice_id, note)
            except PayPalError:
                pass  # best effort — the reminder below still goes out
        payload: dict[str, Any] = {"send_to_recipient": True}
        if subject:
            payload["subject"] = subject
        if note:
            payload["note"] = note
        self._request(
            "POST", self._invoice_path(invoice_id, "/remind"), json_body=payload
        )

    def cancel(self, invoice_id: str, subject: str = "", note: str = "") -> None:
        """Cancel a sent, still-payable invoice (202/204 on success).

        Empty ``subject``/``note`` strings are omitted from the payload; the
        recipient is notified of the cancellation.
        """
        payload: dict[str, Any] = {"send_to_recipient": True}
        if subject:
            payload["subject"] = subject
        if note:
            payload["note"] = note
        self._request(
            "POST", self._invoice_path(invoice_id, "/cancel"), json_body=payload
        )

    def get(self, invoice_id: str) -> Invoice:
        """Fetch one invoice by id and return it normalized."""
        response = self._request("GET", self._invoice_path(invoice_id))
        return self._to_invoice(self._invoice_body(response))

    def list_invoices(self) -> list[Invoice]:
        """List every invoice (newest first), following pagination.

        Fetches up to ``_MAX_LIST_PAGES`` pages of ``_LIST_PAGE_SIZE`` items,
        stopping on ``total_pages`` when present, else on a missing ``next``
        link or an empty page. List payloads are sparser than a full GET (no
        ``items``, often no metadata), so each entry is normalized defensively
        without issuing per-invoice GETs; entries without an id are skipped. A
        page that is not a JSON object raises rather than reading as an empty
        book (the app would replace its whole invoice cache with it).
        """
        invoices: list[Invoice] = []
        for page in range(1, _MAX_LIST_PAGES + 1):
            response = self._request(
                "GET",
                _INVOICES_PATH,
                params={
                    "page": page,
                    "page_size": _LIST_PAGE_SIZE,
                    "total_required": "true",
                },
            )
            try:
                data = response.json()
            except ValueError:
                data = None
            if not isinstance(data, dict):
                raise self._unusable_reply(response, "an invoice list")
            raw_items = data.get("items")
            page_items = raw_items if isinstance(raw_items, list) else []
            invoices.extend(
                self._to_invoice(item)
                for item in page_items
                if isinstance(item, dict) and item.get("id")
            )
            if not page_items:
                break
            total_pages = data.get("total_pages")
            if isinstance(total_pages, int):
                if page >= total_pages:
                    break
            else:
                links = data.get("links")
                has_next = isinstance(links, list) and any(
                    _as_dict(link).get("rel") == "next" for link in links
                )
                if not has_next:
                    break
        invoices.sort(key=lambda inv: (inv.issue_date, inv.number), reverse=True)
        return invoices

    def record_payment(
        self, invoice_id: str, amount: str, method: str = "OTHER", note: str = ""
    ) -> Invoice:
        """Record an externally received payment and return the refreshed invoice.

        The invoice is fetched first so the payment carries its own currency
        (and that currency's precision, see :func:`_paypal_amount`); an explicit
        amount is always sent (omitting it would make PayPal settle the entire
        invoice). PayPal flips the status to ``MARKED_AS_PAID`` when nothing
        remains due, else ``PARTIALLY_PAID``.
        """
        try:
            money(amount)
        except ValueError:
            raise PayPalError(
                f"invalid payment amount: {amount!r}",
                name="INVALID_AMOUNT",
                status_code=422,
            ) from None
        current = self.get(invoice_id)
        payload: dict[str, Any] = {
            "method": method,
            "amount": {
                "currency_code": current.currency,
                "value": _paypal_amount(amount, current.currency),
            },
        }
        if note:
            payload["note"] = note
        self._request(
            "POST", self._invoice_path(invoice_id, "/payments"), json_body=payload
        )
        return self.get(invoice_id)

    def delete_draft(self, invoice_id: str) -> None:
        """Delete a DRAFT (or SCHEDULED) invoice; PayPal answers 204."""
        self._request("DELETE", self._invoice_path(invoice_id))

    # ------------------------------------------------------------- webhooks --
    def verify_webhook(self, headers: Mapping[str, str], body: bytes) -> WebhookVerification:
        """Ask PayPal whether a webhook delivery is genuine (postback check).

        Sends the delivery's PAYPAL-* headers, PAYPAL_WEBHOOK_ID and the event
        to POST /v1/notifications/verify-webhook-signature. PayPal wants the
        event back "exactly as it was received", so the raw body is spliced
        into the request verbatim: parsing and re-serializing it could reorder
        keys or reformat numbers and fail a genuine delivery.

        PayPal refusing the request itself (400/404/422) is a "not verified";
        PayPal being unreachable or failing (5xx, 401, 429) raises
        ``PayPalError``, so the delivery is answered non-2xx and redelivered.
        """
        if not self._webhook_id:
            return WebhookVerification(
                False,
                "paypal",
                "PAYPAL_WEBHOOK_ID is not set, so PayPal events cannot be verified: "
                "run `billhound webhooks register` and restart Billhound",
            )
        fields, problem = signature_fields(headers)
        if problem:
            return WebhookVerification(False, "paypal", problem)
        try:
            event_text = body.decode("utf-8")
            if not isinstance(json.loads(event_text), dict):
                raise ValueError("not an object")
        except ValueError:  # UnicodeDecodeError included
            return WebhookVerification(False, "paypal", "the body is not a JSON event")
        head = json.dumps({**fields, "webhook_id": self._webhook_id})
        payload = f'{head[:-1]}, "webhook_event": {event_text}}}'.encode("utf-8")
        try:
            response = self._request(
                "POST",
                _VERIFY_WEBHOOK_PATH,
                content=payload,
                headers={"Content-Type": "application/json"},
            )
        except PayPalError as exc:
            if exc.status_code in (400, 404, 422):
                return WebhookVerification(
                    False, "paypal", f"PayPal would not verify it ({exc.name}): {exc.message}"
                )
            raise
        status = str(self._json_body(response).get("verification_status") or "")
        if status == "SUCCESS":
            return WebhookVerification(True, "paypal")
        return WebhookVerification(
            False, "paypal", f"PayPal's verification_status is {status or 'missing'}"
        )

    def create_webhook(self, url: str, event_types: Sequence[str]) -> dict:
        """Subscribe ``url`` to ``event_types`` on this app; returns PayPal's
        webhook object (its ``id`` is PAYPAL_WEBHOOK_ID)."""
        response = self._request(
            "POST",
            _WEBHOOKS_PATH,
            json_body={"url": url, "event_types": [{"name": name} for name in event_types]},
        )
        hook = self._json_body(response)
        if not hook.get("id"):
            raise self._unusable_reply(response, "a webhook id")
        return hook

    def list_webhooks(self) -> list[dict]:
        """This app's webhooks, as PayPal lists them."""
        response = self._request("GET", _WEBHOOKS_PATH, params={"anchor_type": "APPLICATION"})
        hooks = self._json_body(response).get("webhooks")
        return [h for h in hooks if isinstance(h, dict)] if isinstance(hooks, list) else []
