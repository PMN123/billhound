"""SQLite persistence + aggregates.

One file, WAL mode, a fresh connection per operation (cheap, thread-safe for
FastAPI's threadpool). The store owns: the normalized invoice cache, reminder
history, the event log, and small key-value settings. It also computes every
aggregate the dashboard shows, so the numbers the AI brief receives are the
same numbers the UI renders — the brief can't hallucinate what it never saw.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator, Optional

from .models import (
    Brief,
    ClientStats,
    Invoice,
    OPEN_STATUSES,
    ReminderDraft,
    STATUS_MARKED_AS_PAID,
    STATUS_PAID,
    fmt_money,
    money,
)
from .risk import grade_for, score_client

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS invoices (
    id TEXT PRIMARY KEY,
    json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id TEXT NOT NULL,
    invoice_number TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL,
    tone TEXT NOT NULL,
    subject TEXT NOT NULL,
    note TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    source TEXT NOT NULL DEFAULT 'fallback',
    created_at TEXT NOT NULL,
    sent_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_reminders_invoice ON reminders(invoice_id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS mock_invoices (
    id TEXT PRIMARY KEY,
    json TEXT NOT NULL
);
"""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ kv --
    def get_kv(self, key: str, default: str = "") -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_kv(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO kv(key,value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_kv_json(self, key: str) -> Optional[dict]:
        raw = self.get_kv(key)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    # ------------------------------------------------------------ invoices --
    def upsert_invoices(self, invoices: list[Invoice]) -> None:
        now = _utcnow().isoformat()
        with self._conn() as conn:
            for inv in invoices:
                conn.execute(
                    "INSERT INTO invoices(id,json,updated_at) VALUES(?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET json=excluded.json, updated_at=excluded.updated_at",
                    (inv.id, inv.model_dump_json(), now),
                )

    def delete_invoice(self, invoice_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM invoices WHERE id=?", (invoice_id,))

    def get_invoice(self, invoice_id: str) -> Optional[Invoice]:
        with self._conn() as conn:
            row = conn.execute("SELECT json FROM invoices WHERE id=?", (invoice_id,)).fetchone()
        return Invoice.model_validate_json(row["json"]) if row else None

    def all_invoices(self) -> list[Invoice]:
        with self._conn() as conn:
            rows = conn.execute("SELECT json FROM invoices").fetchall()
        invoices = [Invoice.model_validate_json(r["json"]) for r in rows]
        invoices.sort(key=lambda i: (i.issue_date, i.number), reverse=True)
        return invoices

    def replace_all_invoices(self, invoices: list[Invoice]) -> None:
        """Full refresh (sandbox list sync): replaces the cache atomically."""
        now = _utcnow().isoformat()
        with self._conn() as conn:
            conn.execute("DELETE FROM invoices")
            for inv in invoices:
                conn.execute(
                    "INSERT INTO invoices(id,json,updated_at) VALUES(?,?,?)",
                    (inv.id, inv.model_dump_json(), now),
                )

    # ----------------------------------------------------------- reminders --
    def add_reminder(self, draft: ReminderDraft) -> ReminderDraft:
        created = (draft.created_at or _utcnow()).isoformat()
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO reminders(invoice_id,invoice_number,stage,tone,subject,note,"
                "rationale,status,source,created_at,sent_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    draft.invoice_id,
                    draft.invoice_number,
                    draft.stage,
                    draft.tone,
                    draft.subject,
                    draft.note,
                    draft.rationale,
                    draft.status,
                    draft.source,
                    created,
                    draft.sent_at.isoformat() if draft.sent_at else None,
                ),
            )
            draft.id = cur.lastrowid
        draft.created_at = datetime.fromisoformat(created)
        return draft

    @staticmethod
    def _row_to_reminder(row: sqlite3.Row) -> ReminderDraft:
        return ReminderDraft(
            id=row["id"],
            invoice_id=row["invoice_id"],
            invoice_number=row["invoice_number"],
            stage=row["stage"],
            tone=row["tone"],
            subject=row["subject"],
            note=row["note"],
            rationale=row["rationale"],
            status=row["status"],
            source=row["source"],
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            sent_at=datetime.fromisoformat(row["sent_at"]) if row["sent_at"] else None,
        )

    def get_reminder(self, reminder_id: int) -> Optional[ReminderDraft]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
        return self._row_to_reminder(row) if row else None

    def reminders_for(self, invoice_id: str, status: Optional[str] = None) -> list[ReminderDraft]:
        q = "SELECT * FROM reminders WHERE invoice_id=?"
        args: list[Any] = [invoice_id]
        if status:
            q += " AND status=?"
            args.append(status)
        q += " ORDER BY id"
        with self._conn() as conn:
            rows = conn.execute(q, args).fetchall()
        return [self._row_to_reminder(r) for r in rows]

    def reminders_by_status(self, status: str) -> list[ReminderDraft]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE status=? ORDER BY id", (status,)
            ).fetchall()
        return [self._row_to_reminder(r) for r in rows]

    def update_reminder_content(self, reminder_id: int, subject: str, note: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE reminders SET subject=?, note=? WHERE id=? AND status='pending'",
                (subject, note, reminder_id),
            )

    def mark_reminder(
        self,
        reminder_id: int,
        status: str,
        sent: bool = False,
        at: Optional[datetime] = None,
    ) -> None:
        """Update a reminder's status.

        ``at`` is the APP clock's now — callers must pass it so demo
        time-travel and real time agree (the dunning cooldown compares these
        stamps against the app's "today"). The stamp is recorded for sends and
        for dismissals (a dismissal timestamp drives the snooze window).
        """
        stamp = None
        if sent or status == "dismissed":
            stamp = (at or _utcnow()).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE reminders SET status=?, sent_at=COALESCE(?, sent_at) WHERE id=?",
                (status, stamp, reminder_id),
            )

    def last_reminder_for(self, invoice_id: str) -> Optional[ReminderDraft]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM reminders WHERE invoice_id=? ORDER BY id DESC LIMIT 1",
                (invoice_id,),
            ).fetchone()
        return self._row_to_reminder(row) if row else None

    def sent_reminder_stats(self) -> dict[str, dict[str, Any]]:
        """Per-invoice: how many reminders sent and when the last went out."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT invoice_id, COUNT(*) AS n, MAX(sent_at) AS last "
                "FROM reminders WHERE status='sent' GROUP BY invoice_id"
            ).fetchall()
        return {
            r["invoice_id"]: {
                "count": r["n"],
                "last_sent_at": datetime.fromisoformat(r["last"]) if r["last"] else None,
            }
            for r in rows
        }

    def prune_pending_reminders(self, invoice_id: str) -> None:
        """Drop stale pending drafts for an invoice (e.g., it just got paid)."""
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM reminders WHERE invoice_id=? AND status='pending'", (invoice_id,)
            )

    # -------------------------------------------------------------- events --
    def log_event(self, kind: str, payload: Optional[dict] = None) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO events(ts,kind,payload) VALUES(?,?,?)",
                (_utcnow().isoformat(), kind, json.dumps(payload or {})),
            )

    def recent_events(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT ts,kind,payload FROM events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {"ts": r["ts"], "kind": r["kind"], "payload": json.loads(r["payload"])}
            for r in rows
        ]

    # ---------------------------------------------------------- aggregates --
    def stats(self, today: date) -> dict:
        invoices = self.all_invoices()
        outstanding = Decimal("0")
        overdue_amount = Decimal("0")
        overdue_count = 0
        collected_30d = Decimal("0")
        days_to_pay: list[int] = []
        buckets = {"current": Decimal("0"), "1-7": Decimal("0"), "8-21": Decimal("0"),
                   "22-45": Decimal("0"), "46+": Decimal("0")}

        for inv in invoices:
            if inv.status in OPEN_STATUSES:
                due = money(inv.due_amount)
                outstanding += due
                od = inv.days_overdue(today)
                if od > 0:
                    overdue_amount += due
                    overdue_count += 1
                    if od <= 7:
                        buckets["1-7"] += due
                    elif od <= 21:
                        buckets["8-21"] += due
                    elif od <= 45:
                        buckets["22-45"] += due
                    else:
                        buckets["46+"] += due
                else:
                    buckets["current"] += due
            elif inv.status in (STATUS_PAID, STATUS_MARKED_AS_PAID) and inv.paid_at:
                paid_day = inv.paid_at.date()
                if (today - paid_day).days <= 30:
                    collected_30d += money(inv.total)
                days_to_pay.append((paid_day - inv.issue_date).days)

        return {
            "outstanding": fmt_money(outstanding),
            "overdue_amount": fmt_money(overdue_amount),
            "overdue_count": overdue_count,
            "open_count": sum(1 for i in invoices if i.status in OPEN_STATUSES),
            "collected_30d": fmt_money(collected_30d),
            "avg_days_to_pay": round(sum(days_to_pay) / len(days_to_pay), 1) if days_to_pay else None,
            "aging_buckets": {k: fmt_money(v) for k, v in buckets.items()},
            "invoice_count": len(invoices),
            "as_of": today.isoformat(),
        }

    def client_stats(self, today: date) -> list[ClientStats]:
        invoices = self.all_invoices()
        reminder_stats = self.sent_reminder_stats()
        by_client: dict[str, list[Invoice]] = {}
        for inv in invoices:
            by_client.setdefault(inv.client_email.lower(), []).append(inv)

        out: list[ClientStats] = []
        for email, invs in by_client.items():
            name = invs[0].client_name
            open_invs = [i for i in invs if i.status in OPEN_STATUSES]
            settled = [
                i for i in invs
                if i.status in (STATUS_PAID, STATUS_MARKED_AS_PAID) and i.paid_at
            ]
            outstanding = sum((money(i.due_amount) for i in open_invs), Decimal("0"))
            overdue_outstanding = sum(
                (money(i.due_amount) for i in open_invs if i.days_overdue(today) > 0),
                Decimal("0"),
            )
            total_billed = sum((money(i.total) for i in invs), Decimal("0"))

            lates: list[int] = []
            dtp: list[int] = []
            for i in settled:
                paid_day = i.paid_at.date()
                dtp.append((paid_day - i.issue_date).days)
                if i.due_date is not None:
                    lates.append(max(0, (paid_day - i.due_date).days))
            late_payments = [d for d in lates if d > 0]
            late_ratio = (len(late_payments) / len(lates)) if lates else 0.0
            avg_days_late = (sum(late_payments) / len(late_payments)) if late_payments else 0.0
            open_reminders = sum(
                reminder_stats.get(i.id, {}).get("count", 0) for i in open_invs
            )

            score = score_client(
                settled_count=len(settled),
                late_ratio=late_ratio,
                avg_days_late=avg_days_late,
                overdue_outstanding=overdue_outstanding,
                total_billed=total_billed,
                open_reminder_count=open_reminders,
            )
            out.append(
                ClientStats(
                    name=name,
                    email=email,
                    invoice_count=len(invs),
                    open_count=len(open_invs),
                    paid_count=len(settled),
                    outstanding=fmt_money(outstanding),
                    avg_days_to_pay=round(sum(dtp) / len(dtp), 1) if dtp else None,
                    late_ratio=round(late_ratio, 3),
                    avg_days_late=round(avg_days_late, 1),
                    score=score,
                    grade=grade_for(score),
                )
            )
        out.sort(key=lambda c: c.score)
        return out

    # ---------------------------------------------------------------- brief --
    def cached_brief(self, today: date) -> Optional[Brief]:
        data = self.get_kv_json("brief_cache")
        if not data:
            return None
        if data.get("for_date") != today.isoformat():
            return None
        try:
            return Brief.model_validate(data["brief"])
        except Exception:
            return None

    def cache_brief(self, brief: Brief, today: date) -> None:
        self.set_kv(
            "brief_cache",
            json.dumps({"for_date": today.isoformat(), "brief": brief.model_dump(mode="json")}),
        )
