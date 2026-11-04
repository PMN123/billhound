"""Built-in PayPal simulator ("demo mode").

Implements the same gateway contract as the real sandbox client, with the
same lifecycle rules PayPal enforces (you can't remind a draft, can't cancel a
paid invoice, can't delete anything but a draft...). Judges and first-time
users get the complete product experience with zero credentials; the demo
ribbon in the UI adds payer-side controls ("client pays", "time travel") that
real PayPal obviously doesn't offer.

Distinction kept intentionally: a payment the *client* makes -> PAID, while a
payment *you* record manually -> MARKED_AS_PAID — mirroring PayPal.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Iterator, Optional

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
    STATUS_SENT,
    fmt_money,
    money,
)
from .base import PayPalError, PayPalGateway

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


class MockPayPal(PayPalGateway):
    mode = "demo"

    def __init__(self, db_path: str | Path, clock: Clock) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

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

    def _put(self, inv: Invoice) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO mock_invoices(id,json) VALUES(?,?) "
                "ON CONFLICT(id) DO UPDATE SET json=excluded.json",
                (inv.id, inv.model_dump_json()),
            )

    def _get(self, invoice_id: str) -> Invoice:
        with self._conn() as conn:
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
            due = today + timedelta(days=draft.term_days or DEFAULT_TERM_DAYS)
        if due < today:
            raise PayPalError(
                "due date cannot be in the past",
                name="INVALID_DUE_DATE",
                status_code=422,
            )
        total = sum(
            (money(i.unit_amount) * Decimal(str(i.quantity)) for i in draft.items),
            Decimal("0"),
        )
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
        return inv

    def send(self, invoice_id: str) -> Invoice:
        inv = self._get(invoice_id)
        self._require_status(inv, {STATUS_DRAFT}, "send")
        inv.status = STATUS_SENT
        inv.pay_link = f"https://demo.billhound.invalid/pay/{inv.id}"
        self._put(inv)
        return inv

    def remind(self, invoice_id: str, subject: str, note: str) -> None:
        inv = self._get(invoice_id)
        self._require_status(inv, OPEN_STATUSES, "remind about")
        # The simulator has no inbox; the reminder itself is recorded by the
        # app's store. Nothing else to do here.

    def cancel(self, invoice_id: str, subject: str = "", note: str = "") -> None:
        inv = self._get(invoice_id)
        self._require_status(inv, OPEN_STATUSES | {STATUS_DRAFT}, "cancel")
        inv.status = STATUS_CANCELLED
        inv.due_amount = "0.00"
        self._put(inv)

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
            row = conn.execute(
                "SELECT json FROM mock_invoices WHERE id=?", (invoice_id,)
            ).fetchone()
            if not row:
                raise PayPalError(
                    f"invoice {invoice_id} not found",
                    name="RESOURCE_NOT_FOUND",
                    status_code=404,
                )
            inv = Invoice.model_validate_json(row["json"])
            self._require_status(inv, OPEN_STATUSES, "record a payment against")
            due = money(inv.due_amount)
            if pay <= 0:
                raise PayPalError("payment must be positive", name="INVALID_AMOUNT", status_code=422)
            if pay > due:
                raise PayPalError(
                    f"payment {pay} exceeds amount due {due}",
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
            conn.execute(
                "INSERT INTO mock_invoices(id,json) VALUES(?,?) "
                "ON CONFLICT(id) DO UPDATE SET json=excluded.json",
                (inv.id, inv.model_dump_json()),
            )
        return inv

    def reset(self) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM mock_invoices")
            conn.execute("DELETE FROM mock_kv")
