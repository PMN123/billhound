"""Built-in PayPal simulator ("demo mode").

Implements the same gateway contract as the real sandbox client, with the
same lifecycle rules PayPal enforces (you can't remind or cancel a draft —
drafts are deleted instead — can't cancel a paid or partially paid invoice,
can't delete anything but a draft...). Like the sandbox client, a reminder
writes its message into the invoice's own note. Judges and first-time users
get the complete product experience with zero credentials; the demo ribbon in
the UI adds payer-side controls ("client pays", "time travel") that real
PayPal obviously doesn't offer.

Distinction kept intentionally: a payment the *client* makes -> PAID, while a
payment *you* record manually -> MARKED_AS_PAID — mirroring PayPal.

Webhooks, too: every change PayPal sends an Invoicing event for (created,
paid, cancelled, refunded, and the reminder's note update) queues a
PayPal-shaped event, signed with a key that never leaves this process.
``deliver_webhooks`` hands them to the app's one webhook receiver after the
API call that made the change has answered, as PayPal's delivery would.
"""

from __future__ import annotations

import hmac
import json
import logging
import secrets
import sqlite3
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator, Optional

from ..core.clock import Clock
from ..core.models import (
    Invoice,
    InvoiceDraftInput,
    OPEN_STATUSES,
    STATUS_CANCELLED,
    STATUS_DRAFT,
    STATUS_MARKED_AS_PAID,
    STATUS_PAID,
    STATUS_PARTIALLY_PAID,
    STATUS_REFUNDED,
    STATUS_SENT,
    STATUS_UNPAID,
    fmt_money,
    items_total,
    money,
    money_text,
)
from . import webhooks
from .base import PayPalError, PayPalGateway, WebhookVerification
# The sandbox client's own note merge, so a simulated reminder leaves exactly
# the detail.note that SandboxPayPal's full-replacement PUT would.
from .client import _merge_note

_SCHEMA = """
CREATE TABLE IF NOT EXISTS mock_invoices (
    id TEXT PRIMARY KEY,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mock_kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

DEFAULT_TERM_DAYS = 30

#: PayPal reminds only UNPAID, SENT and PARTIALLY_PAID invoices; anything else
#: (a draft, a paid invoice, PAYMENT_PENDING) gets 422 CANNOT_REMIND_INVOICE.
_REMINDABLE_STATUSES = {STATUS_SENT, STATUS_UNPAID, STATUS_PARTIALLY_PAID}

#: PayPal cancels only sent, unpaid invoices: a draft is deleted instead, and a
#: paid or partially paid one can't be cancelled (CANNOT_CANCEL_DRAFT_INVOICE,
#: CANNOT_CANCEL_PAID_INVOICE).
_CANCELLABLE_STATUSES = OPEN_STATUSES - {STATUS_PARTIALLY_PAID}

#: What a refund made in PayPal itself applies to (Billhound never refunds).
_REFUNDABLE_STATUSES = {STATUS_PAID, STATUS_MARKED_AS_PAID}

log = logging.getLogger("billhound.webhooks")

WebhookListener = Callable[[Mapping[str, str], bytes], Any]


class MockPayPal(PayPalGateway):
    mode = "demo"
    webhook_verification = "simulator"

    def __init__(self, db_path: str | Path, clock: Clock) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
        # Signs this simulator's webhook deliveries; nobody outside the
        # process can produce an event it accepts.
        self._webhook_key = secrets.token_bytes(32)
        #: Where events go (the app's WebhookReceiver.receive). None: no
        #: events are made at all (the smoke tool, tests of the mock itself).
        self.webhook_listener: Optional[WebhookListener] = None
        self._outbox: deque[tuple[dict[str, str], bytes]] = deque()

    # ------------------------------------------------------------ plumbing --
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _next_number(self) -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM mock_kv WHERE key='counter'").fetchone()
            n = int(row["value"]) + 1 if row else 1
            conn.execute(
                "INSERT INTO mock_kv(key,value) VALUES('counter',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(n),),
            )
        return f"{n:04d}"

    @staticmethod
    def _write(conn: sqlite3.Connection, inv: Invoice) -> None:
        conn.execute(
            "INSERT INTO mock_invoices(id,json) VALUES(?,?) "
            "ON CONFLICT(id) DO UPDATE SET json=excluded.json",
            (inv.id, inv.model_dump_json()),
        )

    @staticmethod
    def _read(conn: sqlite3.Connection, invoice_id: str) -> Invoice:
        row = conn.execute(
            "SELECT json FROM mock_invoices WHERE id=?", (invoice_id,)
        ).fetchone()
        if not row:
            raise PayPalError(
                f"invoice {invoice_id} not found",
                name="RESOURCE_NOT_FOUND",
                status_code=404,
            )
        return Invoice.model_validate_json(row["json"])

    def _put(self, inv: Invoice) -> None:
        with self._conn() as conn:
            self._write(conn, inv)

    def _get(self, invoice_id: str) -> Invoice:
        with self._conn() as conn:
            return self._read(conn, invoice_id)

    @staticmethod
    def _require_status(inv: Invoice, allowed: set[str], action: str) -> None:
        if inv.status not in allowed:
            raise PayPalError(
                f"cannot {action} an invoice in status {inv.status}",
                name="INVALID_INVOICE_STATUS",
                status_code=422,
            )

    # ------------------------------------------------------------- gateway --
    def create_draft(self, draft: InvoiceDraftInput) -> Invoice:
        today = self.clock.today()
        if draft.due_date is not None:
            due = draft.due_date
        else:
            # term_days=0 ("net 0") is due today, as in sandbox — not NET-30.
            days = draft.term_days if draft.term_days is not None else DEFAULT_TERM_DAYS
            due = today + timedelta(days=days)
        if due < today:
            raise PayPalError(
                "due date cannot be in the past",
                name="INVALID_DUE_DATE",
                status_code=422,
            )
        total = items_total(draft.items)
        number = draft.number or self._next_number()
        with self._conn() as conn:
            exists = conn.execute(
                "SELECT 1 FROM mock_invoices WHERE id=?", (f"MOCK-{number}",)
            ).fetchone()
        if exists:
            raise PayPalError(
                f"invoice number {number} already exists",
                name="DUPLICATE_INVOICE_NUMBER",
                status_code=422,
            )
        inv = Invoice(
            id=f"MOCK-{number}",
            number=number,
            status=STATUS_DRAFT,
            client_name=draft.client_name,
            client_email=draft.client_email,
            currency=draft.currency,
            total=fmt_money(total),
            due_amount=fmt_money(total),
            issue_date=today,
            due_date=due,
            items=list(draft.items),
            note=draft.note,
            created_at=self.clock.now(),
        )
        self._put(inv)
        self._emit(webhooks.EVENT_CREATED, inv)
        return inv

    def send(self, invoice_id: str) -> Invoice:
        inv = self._get(invoice_id)
        self._require_status(inv, {STATUS_DRAFT}, "send")
        inv.status = STATUS_SENT
        inv.pay_link = f"https://demo.billhound.invalid/pay/{inv.id}"
        self._put(inv)
        return inv

    def remind(self, invoice_id: str, subject: str, note: str) -> None:
        """Mirror SandboxPayPal.remind(): the message goes into the invoice's note.

        PayPal's reminder email ignores custom text, so the sandbox client
        writes it into ``detail.note`` first; doing the same here lets the
        zero-key demo exercise that path. The simulator has no inbox: the
        reminder itself is recorded by the app's store.
        """
        # One immediate transaction, as in _apply_payment: the note write must
        # never overwrite a payment recorded between this read and write.
        updated = None
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            inv = self._read(conn, invoice_id)
            self._require_status(inv, _REMINDABLE_STATUSES, "remind about")
            merged = _merge_note(inv.note, note) if note else inv.note
            if merged != inv.note:  # a retry finds its message there: no write
                inv.note = merged
                self._write(conn, inv)
                updated = inv
        if updated is not None:
            # The sandbox client's note PUT is an invoice update.
            self._emit(webhooks.EVENT_UPDATED, updated)

    def cancel(self, invoice_id: str, subject: str = "", note: str = "") -> None:
        inv = self._get(invoice_id)
        self._require_status(inv, _CANCELLABLE_STATUSES, "cancel")
        inv.status = STATUS_CANCELLED
        inv.due_amount = "0.00"
        self._put(inv)
        self._emit(webhooks.EVENT_CANCELLED, inv)

    def get(self, invoice_id: str) -> Invoice:
        return self._get(invoice_id)

    def list_invoices(self) -> list[Invoice]:
        with self._conn() as conn:
            rows = conn.execute("SELECT json FROM mock_invoices").fetchall()
        invoices = [Invoice.model_validate_json(r["json"]) for r in rows]
        invoices.sort(key=lambda i: (i.issue_date, i.number), reverse=True)
        return invoices

    def record_payment(
        self, invoice_id: str, amount: str, method: str = "OTHER", note: str = ""
    ) -> Invoice:
        return self._apply_payment(invoice_id, amount, marked=True)

    def delete_draft(self, invoice_id: str) -> None:
        inv = self._get(invoice_id)
        self._require_status(inv, {STATUS_DRAFT}, "delete")
        with self._conn() as conn:
            conn.execute("DELETE FROM mock_invoices WHERE id=?", (invoice_id,))

    # ---------------------------------------------------- demo-only extras --
    def simulate_client_payment(self, invoice_id: str, fraction: float = 1.0) -> Invoice:
        """Payer-side payment (the thing real clients do in real PayPal)."""
        inv = self._get(invoice_id)
        due = money(inv.due_amount)
        amount = fmt_money(due * Decimal(str(fraction)))
        return self._apply_payment(invoice_id, amount, marked=False)

    def _apply_payment(self, invoice_id: str, amount: str, *, marked: bool) -> Invoice:
        try:
            pay = money(amount)
        except ValueError:
            raise PayPalError(
                f"invalid payment amount: {amount!r}",
                name="INVALID_AMOUNT",
                status_code=422,
            ) from None
        # Read-modify-write under one immediate transaction so two concurrent
        # payments can't both read the same balance (FastAPI threadpool).
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            inv = self._read(conn, invoice_id)
            self._require_status(inv, OPEN_STATUSES, "record a payment against")
            due = money(inv.due_amount)
            if pay <= 0:
                raise PayPalError("payment must be positive", name="INVALID_AMOUNT", status_code=422)
            if pay > due:
                raise PayPalError(
                    f"payment {money_text(pay, inv.currency)} exceeds amount due {money_text(due, inv.currency)}",
                    name="AMOUNT_EXCEEDS_DUE",
                    status_code=422,
                )
            remaining = due - pay
            inv.due_amount = fmt_money(remaining)
            if remaining == 0:
                inv.status = STATUS_MARKED_AS_PAID if marked else STATUS_PAID
                inv.paid_at = self.clock.now()
            else:
                inv.status = STATUS_PARTIALLY_PAID
            self._write(conn, inv)
        # PayPal's PAID covers "paid, partially paid", and a recorded payment.
        self._emit(webhooks.EVENT_PAID, inv)
        return inv

    def simulate_refund(self, invoice_id: str) -> Invoice:
        """A refund the merchant makes in PayPal itself (Billhound never
        refunds): a paid invoice becomes REFUNDED."""
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            inv = self._read(conn, invoice_id)
            self._require_status(inv, _REFUNDABLE_STATUSES, "refund")
            inv.status = STATUS_REFUNDED
            inv.due_amount = "0.00"
            self._write(conn, inv)
        self._emit(webhooks.EVENT_REFUNDED, inv)
        return inv

    # ------------------------------------------------------------- webhooks --
    def verify_webhook(self, headers: Mapping[str, str], body: bytes) -> WebhookVerification:
        """Accept only deliveries this simulator signed. PayPal itself cannot
        reach a simulator book, so anything else is refused."""
        marker = webhooks.header(headers, webhooks.SIMULATOR_MARKER)
        if not marker:
            return WebhookVerification(
                False,
                "simulator",
                "PayPal simulator mode accepts only events from the built-in simulator "
                f"(this delivery has no {webhooks.SIMULATOR_MARKER} marker)",
            )
        expected = webhooks.simulator_signature(
            self._webhook_key,
            webhooks.header(headers, webhooks.TRANSMISSION_ID),
            webhooks.header(headers, webhooks.TRANSMISSION_TIME),
            body,
        )
        if not hmac.compare_digest(marker.encode("utf-8"), expected.encode("utf-8")):
            return WebhookVerification(
                False, "simulator", f"the {webhooks.SIMULATOR_MARKER} marker was not made by this simulator"
            )
        return WebhookVerification(True, "simulator")

    def _emit(self, event_type: str, inv: Invoice) -> None:
        """Queue the event PayPal would send for a change just committed."""
        if self.webhook_listener is None:
            return
        self._outbox.append(
            webhooks.simulator_delivery(self._webhook_key, event_type, inv, at=self.clock.now())
        )

    @property
    def pending_webhooks(self) -> int:
        return len(self._outbox)

    def deliver_webhooks(self) -> int:
        """Deliver every queued event to the listener, oldest first; returns
        how many it took. A failed delivery never undoes the change it reports
        (PayPal, too, retries notifications, not payments)."""
        delivered = 0
        while True:
            try:
                headers, body = self._outbox.popleft()
            except IndexError:
                return delivered
            listener = self.webhook_listener
            if listener is None:
                continue
            try:
                outcome = listener(headers, body)
            except Exception as exc:  # noqa: BLE001 - logged, never raised into a request
                log.warning("billhound: simulated webhook delivery failed: %s", type(exc).__name__)
                continue
            status = getattr(outcome, "status_code", 200)
            if status >= 300:
                log.warning("billhound: simulated webhook refused: HTTP %s", status)
                continue
            delivered += 1

    def reset(self) -> None:
        self._outbox.clear()  # events about the old book would only 404
        with self._conn() as conn:
            conn.execute("DELETE FROM mock_invoices")
            conn.execute("DELETE FROM mock_kv")
