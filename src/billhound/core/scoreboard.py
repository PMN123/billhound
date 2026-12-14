"""Who still owes what: the Scoreboard page, one row per client.

Pure aggregation, like the dunning policy it leans on: the invoice book, the
store's per-client stats (grade, lateness) and the reminder history go in,
JSON-ready rows come out; no store, network or AI access. It applies the
dashboard's own money rules, so the scoreboard and the KPI tiles agree to the
cent (tests/test_scoreboard.py holds them to it):

- outstanding: what every open invoice still has due (``Store.stats``);
- overdue: the part of that a reminder could still ask for
  (:func:`dunning.is_chaseable`) on invoices past their due date;
- paid in the last :data:`PAID_WINDOW_DAYS` days: what the dashboard's
  "Collected · 30 days" tile counts (invoices settled in that window);
- paid vs outstanding: of everything billed (open and paid invoices), what
  came in and what is still owed, split into not yet due and overdue.

Each client's next action is the policy's own verdict (:func:`dunning.decide`)
on its most urgent invoice, with the same inputs the chase queue uses, so the
two never disagree. Money stays Decimal until it leaves as a string. A client
billed in more than one currency gets no sums at all (None): never a total
that adds dollars to euros.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Optional

from . import dunning
from .models import (
    ClientStats,
    Invoice,
    OPEN_STATUSES,
    STATUS_DRAFT,
    STATUS_MARKED_AS_PAID,
    STATUS_PAID,
    STATUS_PAYMENT_PENDING,
    fmt_money,
    money,
)

__all__ = [
    "ACTIONS",
    "DUE_TODAY",
    "MONEY_FIELDS",
    "NEEDS_YOU",
    "PAID_WINDOW_DAYS",
    "build",
    "decisions_for",
    "next_action",
]

#: "Paid · 30 days": the same window, and the same rule, as Store.stats'
#: collected_30d (an invoice paid in full no more than 30 days ago).
PAID_WINDOW_DAYS = 30

_PAID = frozenset({STATUS_PAID, STATUS_MARKED_AS_PAID})
#: Invoices that bill the client: open ones and paid ones. Drafts have billed
#: nobody yet; cancelled and refunded ones no longer do (as in core/store.py).
_BILLED = frozenset(OPEN_STATUSES | _PAID)

#: Every row's money, as decimal strings (None when its currencies mix).
MONEY_FIELDS = ("billed", "paid", "outstanding", "overdue", "current", "paid_30d")

#: Next-action kinds, most urgent first: the order the Next action column sorts in.
ACTIONS = (
    "approve_final",  # a final notice is due: only the freelancer can send it
    "call",           # the hard cap is reached: time for a conversation
    "send_reminder",  # a gentle or firm reminder is due today
    "send_draft",     # an invoice saved as a draft has billed nobody yet
    "wait",           # overdue, but the frequency cap or a skip holds the next nudge
    "pending",        # paid; PayPal is holding the money for review
    "not_due",        # open, not yet due
    "no_due_date",    # open with no due date: never overdue, never chased
    "paid_up",        # nothing owed, and something was paid
    "nothing_owed",   # nothing owed and nothing paid (say, only cancelled invoices)
)
_RANK = {kind: rank for rank, kind in enumerate(ACTIONS)}
#: Kinds only a human can act on.
NEEDS_YOU = frozenset({"approve_final", "call"})
#: Kinds where the policy wants a reminder out today.
DUE_TODAY = frozenset({"approve_final", "send_reminder"})
_SEVERITY = {stage.key: rank for rank, stage in enumerate(dunning.STAGES)}


def _on(d: date) -> str:
    """A nearby date as people say it: ``Nov 8``."""
    return f"{d:%b} {d.day}"


def _iso(d: Optional[date]) -> Optional[str]:
    return d.isoformat() if d is not None else None


def decisions_for(
    invoices: list[Invoice],
    sent_stats: dict[str, dict],
    today: date,
    skipped: Optional[dict[str, datetime]] = None,
) -> dict[str, dunning.Decision]:
    """The policy's verdict on every open invoice, judged exactly as
    :func:`dunning.plan_book` judges it for the chase queue."""
    skipped = skipped or {}
    out: dict[str, dunning.Decision] = {}
    for inv in invoices:
        if inv.status not in OPEN_STATUSES:
            continue
        history = sent_stats.get(inv.id) or {}
        out[inv.id] = dunning.decide(
            invoice=inv,
            days_overdue=inv.days_overdue(today),
            sent_count=int(history.get("count", 0)),
            last_sent_at=history.get("last_sent_at"),
            today=today,
            skipped_at=skipped.get(inv.id),
        )
    return out


def _invoice_action(inv: Invoice, d: Optional[dunning.Decision]):
    """(kind, label, detail lines, date) for one invoice, or None when it
    asks nothing of anyone (settled, or open with nothing left due)."""
    n = inv.number
    if inv.status == STATUS_DRAFT:
        return ("send_draft", f"Send draft {n}",
                [f"Invoice {n} is still a draft: the client has not been billed for it yet."], None)
    if inv.status not in OPEN_STATUSES or d is None:
        return None
    if inv.status == STATUS_PAYMENT_PENDING:
        return ("pending", f"Payment pending · {n}",
                ["The client has paid; PayPal is holding the money for review, so there is nobody to chase."],
                None)
    if d.remind:
        if d.requires_approval:
            return ("approve_final", f"Approve final notice · {n}",
                    [d.reason, "Final notices never go out on autopilot: only you can send one."],
                    d.next_eligible_on)
        return ("send_reminder", f"Send {d.stage} reminder · {n}",
                [d.reason, "Approve it on the Chase page, or let autopilot send it."], d.next_eligible_on)
    if d.stop == "max_reminders":
        return ("call", f"Call them · {n}",
                [d.reason, f"Billhound sends at most {d.max_reminders} reminders per invoice."], None)
    if d.stop in ("frequency_cap", "snooze"):
        return ("wait", f"Next nudge {_on(d.next_eligible_on)} · {n}", [d.reason], d.next_eligible_on)
    if d.stop == "overdue":
        if inv.due_date is None:
            return ("no_due_date", f"No due date · {n}",
                    [f"Invoice {n} has no due date, so it is never overdue and never chased."], None)
        return ("not_due", f"Not due until {_on(inv.due_date)} · {n}",
                [f"Invoice {n} is due {_on(inv.due_date)}: nothing to chase yet."], inv.due_date)
    return None  # status or balance stop on an open invoice: nothing left to ask for


def _urgency(found: tuple) -> tuple:
    inv, kind, _label, _detail, on, d = found
    severity = _SEVERITY.get(d.stage, -1) if d is not None and d.stage else -1
    days = d.days_overdue if d is not None else 0
    return (_RANK[kind], -severity, on.toordinal() if on else 0, -days, -money(inv.due_amount), inv.number)


def next_action(invoices: list[Invoice], decisions: dict[str, dunning.Decision]) -> dict:
    """What happens next for one client: the most urgent of its invoices'
    actions (see :data:`ACTIONS`), plus the others that want something today
    (``also``, their labels; ``more``, how many).

    ``decision`` is the chosen invoice's whole dunning verdict (what the chase
    cards' chips show), or None for kinds the policy does not judge.
    """
    found = []
    for inv in invoices:
        d = decisions.get(inv.id)
        act = _invoice_action(inv, d)
        if act is not None:
            found.append((inv, *act, d))
    if not found:
        paid = sum(1 for i in invoices if i.status in _PAID)
        kind = "paid_up" if paid else "nothing_owed"
        detail = (
            [f"{paid} invoice{'' if paid == 1 else 's'} paid, and nothing is owed."]
            if paid
            else ["Nothing is owed, and no invoice has been paid yet."]
        )
        return {
            "kind": kind, "label": "All paid up" if paid else "Nothing owed", "detail": detail,
            "invoice_id": None, "number": None, "stage": None, "on": None,
            "needs_you": False, "due_today": False, "more": 0, "also": [], "rank": _RANK[kind],
            "decision": None,
        }
    found.sort(key=_urgency)
    inv, kind, label, detail, on, d = found[0]
    # The client's other invoices that also want something today.
    also = [f[2] for f in found[1:] if f[1] in NEEDS_YOU | DUE_TODAY]
    return {
        "kind": kind, "label": label, "detail": detail,
        "invoice_id": inv.id, "number": inv.number, "stage": d.stage if d is not None else None,
        "on": _iso(on), "needs_you": kind in NEEDS_YOU, "due_today": kind in DUE_TODAY,
        "more": len(also), "also": also, "rank": _RANK[kind],
        "decision": d.to_dict() if d is not None else None,
    }


def _client_row(c: ClientStats, invoices: list[Invoice], decisions: dict, today: date) -> dict:
    billed = [i for i in invoices if i.status in _BILLED]
    codes = sorted({i.currency for i in (billed or invoices)})
    currency = codes[0] if len(codes) == 1 else None
    zero = Decimal("0")
    paid = outstanding = overdue = paid_30d = zero
    overdue_count = oldest = 0
    for inv in billed:
        total, due = money(inv.total), money(inv.due_amount)
        if inv.status in _PAID:
            paid += total
            if inv.paid_at is not None and (today - inv.paid_at.date()).days <= PAID_WINDOW_DAYS:
                paid_30d += total
            continue
        paid += max(total - due, zero)  # a part-payment already in
        outstanding += due
        days = inv.days_overdue(today)
        if days > 0 and dunning.is_chaseable(inv):
            overdue += due
            overdue_count += 1
            oldest = max(oldest, days)
    amounts = {
        "billed": paid + outstanding,
        "paid": paid,
        "outstanding": outstanding,
        "overdue": overdue,
        "current": outstanding - overdue,  # not yet due, or a payment pending review
        "paid_30d": paid_30d,
    }
    b = c.breakdown
    return {
        "id": c.email,
        "name": c.name,
        "email": c.email,
        "currency": currency,
        "currencies": codes,
        **{k: (fmt_money(v) if currency else None) for k, v in amounts.items()},
        "owes": outstanding > 0,
        "has_overdue": overdue > 0,
        "invoice_count": c.invoice_count,
        "open_count": c.open_count,
        "paid_count": c.paid_count,
        "overdue_count": overdue_count,
        "oldest_overdue_days": oldest,
        "avg_days_to_pay": c.avg_days_to_pay,
        "avg_days_late": c.avg_days_late,
        "late_ratio": c.late_ratio,
        "late_count": b.late_count if b else 0,
        "ratio_sample": b.ratio_sample if b else 0,
        "score": c.score,
        "grade": c.grade,
        "breakdown": b.model_dump(mode="json") if b else None,
        "next_action": next_action(invoices, decisions),
    }


def _amount(value: Optional[str]) -> Decimal:
    return money(value) if value is not None else Decimal("-1")  # mixed currencies sort last


def _totals(rows: list[dict]) -> dict:
    codes = {r["currency"] for r in rows}
    currency = next(iter(codes)) if len(codes) == 1 and None not in codes else None
    sums = {
        k: (fmt_money(sum((money(r[k]) for r in rows), Decimal("0"))) if currency else None)
        for k in MONEY_FIELDS
    }
    return {
        "clients": len(rows),
        "currency": currency,
        **sums,
        "owing": sum(1 for r in rows if r["owes"]),
        "overdue_clients": sum(1 for r in rows if r["has_overdue"]),
        "overdue_count": sum(r["overdue_count"] for r in rows),
        "needs_you": sum(1 for r in rows if r["next_action"]["needs_you"]),
        "due_today": sum(1 for r in rows if r["next_action"]["due_today"]),
    }


def build(
    invoices: list[Invoice],
    client_stats: list[ClientStats],
    sent_stats: dict[str, dict],
    today: date,
    skipped: Optional[dict[str, datetime]] = None,
) -> dict:
    """The whole scoreboard: one row per client (the store's client stats
    name and grade them), most overdue money first, and the book's totals.

    Args:
        invoices: The invoice book, any statuses.
        client_stats: ``Store.client_stats(today)`` for the same book.
        sent_stats: ``Store.sent_reminder_stats()``.
        today: The business date (the virtual clock's).
        skipped: ``Store.dismissed_stamps()``: a skipped draft snoozes its invoice.
    """
    decisions = decisions_for(invoices, sent_stats, today, skipped)
    by_email: dict[str, list[Invoice]] = {}
    for inv in invoices:
        by_email.setdefault(inv.client_email.lower(), []).append(inv)
    rows = [_client_row(c, by_email.get(c.email, []), decisions, today) for c in client_stats]
    rows.sort(key=lambda r: (-_amount(r["overdue"]), -_amount(r["outstanding"]), r["name"].lower()))
    totals = _totals(rows)
    return {
        "as_of": today.isoformat(),
        "paid_window_days": PAID_WINDOW_DAYS,
        "currency": totals["currency"],  # the book's one currency, or None when they mix
        "clients": rows,
        "totals": totals,
        "actions": list(ACTIONS),
    }
