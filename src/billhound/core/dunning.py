"""Dunning policy: whether to chase an overdue invoice today, and how hard.

This is the decision core of Billhound's collections loop — pure,
deterministic logic with no store, AI, or network access. The API layer
(``/api/chase/queue``) hands it the current invoice book plus per-invoice
reminder history and gets back an ordered chase plan; the AI layer only
writes the words, never decides *whether* to nag.

The policy is locked:

- **Stages by days overdue** — ``gentle`` (1-14 days), ``firm`` (15-30),
  ``final`` (31+). Tone escalates, professionalism doesn't: no legal
  threats at any stage.
- **Frequency cap** — at least :data:`MIN_DAYS_BETWEEN_REMINDERS` full
  days between reminders on the same invoice, compared on calendar
  *dates* (not elapsed hours), so a reminder sent late in the evening
  doesn't quietly postpone the next one by a day.
- **Hard cap** — at most :data:`MAX_REMINDERS` reminders ever go out per
  invoice; past that, the next step is a human conversation.
- Only invoices whose status is in :data:`CHASEABLE_STATUSES`, that still
  have money due, *and* that are at least one full day overdue are chased.
  Everything else is skipped with a human-readable reason.
- **Snooze** — a draft the user skipped quiets its invoice for one
  frequency-cap window (the API passes the skip time in).

:func:`decide` returns the whole verdict as a :class:`Decision`: every rule
it checked and what it found, the stage and why, the cap's next-eligible
date, reminders used of the maximum, the stop condition if any, and the
final-notice lock. The chase API sends it to the UI as the policy chips on
each card; :func:`should_remind` is the same verdict as ``(ok, reason)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Optional

from .models import (
    Invoice,
    STATUS_PARTIALLY_PAID,
    STATUS_SENT,
    STATUS_UNPAID,
    money,
    money_text,
)

__all__ = [
    "CHASEABLE_STATUSES",
    "MAX_REMINDERS",
    "MIN_DAYS_BETWEEN_REMINDERS",
    "RULES",
    "STAGES",
    "Check",
    "Decision",
    "FinalNoticeLocked",
    "Stage",
    "build_chase_queue",
    "decide",
    "is_chaseable",
    "plan_book",
    "policy_summary",
    "should_remind",
    "stage_for",
]

#: Statuses a reminder can go out for. Narrower than
#: :data:`billhound.core.models.OPEN_STATUSES`: ``PAYMENT_PENDING`` means the
#: payer has already paid and PayPal is holding the money for review, so the
#: balance is still open but there is nobody to chase. PayPal's own rule
#: agrees: "Only UNPAID, SENT and PARTIALLY_PAID invoices can be reminded."
CHASEABLE_STATUSES = frozenset({STATUS_SENT, STATUS_UNPAID, STATUS_PARTIALLY_PAID})

#: Minimum number of full calendar days between two reminders on the same
#: invoice. Compared on dates: ``(today - last_sent_at.date()).days``.
MIN_DAYS_BETWEEN_REMINDERS = 4

#: Hard ceiling on automated reminders per invoice. Once reached, Billhound
#: stops nagging and tells the freelancer to pick up the phone.
MAX_REMINDERS = 5


@dataclass(frozen=True)
class Stage:
    """One rung of the escalation ladder.

    Attributes:
        key: Stable machine identifier (``"gentle"`` | ``"firm"`` |
            ``"final"``) — stored on reminder drafts and matched by the
            API and UI.
        name: Human-readable label for the stage.
        days_min: Inclusive lower bound of days overdue for this stage.
        days_max: Inclusive upper bound, or ``None`` for the open-ended
            last stage.
        description: Voice briefing for whoever writes the reminder copy
            (AI skill or deterministic template).
    """

    key: str
    name: str
    days_min: int
    days_max: int | None
    description: str


#: The escalation ladder, ordered mildest first. Stages are contiguous from
#: day 1 and the last stage is open-ended, so every overdue day count maps
#: to exactly one stage.
STAGES: list[Stage] = [
    Stage(
        key="gentle",
        name="Gentle nudge",
        days_min=1,
        days_max=14,
        description=(
            "A friendly nudge that assumes good faith — the invoice may "
            "simply have slipped through — and makes paying easy."
        ),
    ),
    Stage(
        key="firm",
        name="Firm reminder",
        days_min=15,
        days_max=30,
        description=(
            "Professional and direct: states plainly how many days overdue "
            "the invoice is and asks for a concrete payment date."
        ),
    ),
    Stage(
        key="final",
        name="Final notice",
        days_min=31,
        days_max=None,
        description=(
            "A clear final notice — still professional, no legal threats. "
            "States that this is the last automated reminder and that the "
            "next step is a direct conversation."
        ),
    ),
]

#: Stage key -> severity rank (higher = more urgent), derived from the
#: ladder order so the queue sort can't drift from the policy.
_SEVERITY: dict[str, int] = {stage.key: rank for rank, stage in enumerate(STAGES)}


def _ordinal(n: int) -> str:
    """Render ``n`` as an English ordinal: 1 -> ``1st``, 2 -> ``2nd`` ..."""
    if 10 <= n % 100 <= 20:  # 11th-13th (and the rest of the teens)
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _days(n: int) -> str:
    """Pluralize a day count: ``1 day``, ``2 days``."""
    return f"{n} day" if n == 1 else f"{n} days"


def _on(d: date) -> str:
    """A nearby date as people say it: ``Nov 8``."""
    return f"{d:%b} {d.day}"


def _ago(days_since: int) -> str:
    return "today" if days_since <= 0 else f"{_days(days_since)} ago"


def _window(stage: Stage) -> str:
    """The stage's band of days overdue: ``1-14 days`` / ``31+ days``."""
    if stage.days_max is None:
        return f"{stage.days_min}+ days"
    return f"{stage.days_min}\u2013{stage.days_max} days"


def is_chaseable(invoice: Invoice) -> bool:
    """Whether the client still owes money a reminder could ask for.

    True when the status is in :data:`CHASEABLE_STATUSES` *and* something is
    still due. Ignores due dates and caps; the store uses it so that only
    chaseable money counts as overdue, and :func:`should_remind` applies the
    same two checks (with their own reasons) before the date and cap checks.
    """
    return invoice.status in CHASEABLE_STATUSES and money(invoice.due_amount) > 0


def stage_for(days_overdue: int) -> Stage | None:
    """Map a days-overdue count to its dunning stage.

    Args:
        days_overdue: How many full days past due the invoice is.

    Returns:
        The matching :class:`Stage`, or ``None`` when the invoice is not
        overdue yet (fewer than 1 day).
    """
    if days_overdue < 1:
        return None
    for stage in STAGES:
        if days_overdue >= stage.days_min and (
            stage.days_max is None or days_overdue <= stage.days_max
        ):
            return stage
    return None  # unreachable with the shipped ladder (last stage is open-ended)


#: The rules :func:`decide` checks, in order of finality. The first that
#: fails is the decision's stop condition and names its reason; the rules
#: after it are not reached (``Check.ok`` is ``None``).
RULES = ("status", "balance", "overdue", "max_reminders", "frequency_cap", "snooze")

#: Stops that hold a due invoice back for now (pacing), as opposed to an
#: invoice there is nothing to chase on (paid, nothing due, not overdue).
_PACING_STOPS = frozenset({"max_reminders", "frequency_cap", "snooze"})


@dataclass(frozen=True)
class Check:
    """One policy rule as judged for one invoice today."""

    rule: str  # one of RULES
    ok: Optional[bool]  # None: not reached (an earlier rule already stopped it)
    detail: str  # what was checked and what it found, in words

    def to_dict(self) -> dict:
        return {"rule": self.rule, "ok": self.ok, "detail": self.detail}


@dataclass(frozen=True)
class Decision:
    """The dunning verdict for one invoice today, with its evidence.

    ``remind`` and ``reason`` are what :func:`should_remind` returns, with the
    snooze rule on top; the other fields are what the verdict rests on, so
    the UI can show the policy instead of asserting it.

    Attributes:
        stop: The stop condition: the first rule in :data:`RULES` that
            failed, or ``None`` when a reminder should go out today.
        stage, stage_name, stage_window: Today's stage for the days overdue
            (``None`` when not overdue) and its band, e.g. ``"15-30 days"``.
        reminders_sent, max_reminders: Reminders used of the hard cap.
        last_sent_on, days_since_last, min_days_between: The frequency cap.
        next_eligible_on: The first day the frequency cap, the snooze and the
            due date all allow a reminder (today when one is due now);
            ``None`` when a status, balance or hard-cap stop means none will
            come.
        next_after_send_on: If today's reminder goes out, the first day the
            next one may; ``None`` when it would be the last automated one,
            or when no reminder is due today.
        snoozed_until: When a skip's quiet window ends (``None``: not snoozed).
        requires_approval: The final-notice lock: a final notice only ever
            goes out on a human's explicit approval, never on autopilot.
    """

    invoice_id: str
    remind: bool
    reason: str
    stop: Optional[str]
    status: str
    days_overdue: int
    stage: Optional[str]
    stage_name: Optional[str]
    stage_window: Optional[str]
    reminders_sent: int
    max_reminders: int
    last_sent_on: Optional[date]
    days_since_last: Optional[int]
    min_days_between: int
    next_eligible_on: Optional[date]
    next_after_send_on: Optional[date]
    snoozed_until: Optional[date]
    requires_approval: bool
    checks: tuple[Check, ...]

    @property
    def autopilot_may_send(self) -> bool:
        """A reminder is due today and it is not a final notice."""
        return self.remind and not self.requires_approval

    def to_dict(self) -> dict:
        """JSON-ready: dates as ISO strings, checks as dicts."""

        def iso(d: Optional[date]) -> Optional[str]:
            return d.isoformat() if d is not None else None

        return {
            "invoice_id": self.invoice_id,
            "remind": self.remind,
            "reason": self.reason,
            "stop": self.stop,
            "status": self.status,
            "days_overdue": self.days_overdue,
            "stage": self.stage,
            "stage_name": self.stage_name,
            "stage_window": self.stage_window,
            "reminders_sent": self.reminders_sent,
            "max_reminders": self.max_reminders,
            "last_sent_on": iso(self.last_sent_on),
            "days_since_last": self.days_since_last,
            "min_days_between": self.min_days_between,
            "next_eligible_on": iso(self.next_eligible_on),
            "next_after_send_on": iso(self.next_after_send_on),
            "snoozed_until": iso(self.snoozed_until),
            "requires_approval": self.requires_approval,
            "autopilot_may_send": self.autopilot_may_send,
            "checks": [c.to_dict() for c in self.checks],
        }


class FinalNoticeLocked(Exception):
    """The final-notice lock refused a send that no person approved in the app.

    A final notice only ever goes out on a person's explicit approval in
    Billhound itself: never on autopilot, and never from an MCP client, with
    or without ``confirm``. Carries the invoice and today's decision.
    """

    def __init__(self, invoice: Invoice, decision: Decision) -> None:
        self.invoice = invoice
        self.decision = decision
        super().__init__(
            f"Invoice {invoice.number} is at the final stage ({decision.days_overdue} days "
            "overdue). A final notice only goes out when a person approves it in the Billhound "
            "app, never through MCP and never on autopilot; the draft stays pending there."
        )


def decide(
    *,
    invoice: Invoice,
    days_overdue: int,
    sent_count: int,
    last_sent_at: datetime | None,
    today: date,
    skipped_at: datetime | None = None,
) -> Decision:
    """Judge one invoice against every rule of the policy, in order.

    Checks run in order of finality (:data:`RULES`): invoice status, balance
    due, overdue-ness, the hard cap, the frequency cap, then a user's skip.
    The first failure is the stop condition and its reason names the most
    fundamental block; later rules are marked not reached.

    Args:
        invoice: The invoice under consideration.
        days_overdue: Precomputed ``invoice.days_overdue(today)``.
        sent_count: How many reminders have already been *sent* for it.
        last_sent_at: When the most recent one went out, or ``None``. Only
            its calendar date is compared against ``today``.
        today: The business date to judge against (demo-clock aware).
        skipped_at: When the user last skipped a draft for it, if that is
            the invoice's latest reminder row; it snoozes the invoice for
            :data:`MIN_DAYS_BETWEEN_REMINDERS` days. ``None``: not skipped.
    """
    gap = timedelta(days=MIN_DAYS_BETWEEN_REMINDERS)
    stage = stage_for(days_overdue)
    last_on = last_sent_at.date() if last_sent_at is not None else None
    days_since = (today - last_on).days if last_on is not None else None
    cap_until = last_on + gap if last_on is not None else None
    skipped_on = skipped_at.date() if skipped_at is not None else None
    quiet = (today - skipped_on).days if skipped_on is not None else None
    snoozed = quiet is not None and quiet < MIN_DAYS_BETWEEN_REMINDERS
    snooze_until = skipped_on + gap if skipped_on is not None else None

    rules: list[tuple[str, bool, str, str]] = []  # (rule, ok, detail, stop reason)
    status = invoice.status
    rules.append((
        "status",
        status in CHASEABLE_STATUSES,
        # The UI prints each check as "<Rule>: <detail>" ("Status: SENT, so ..."),
        # so the detail does not repeat the rule's name.
        f"{status}, so PayPal can remind it" if status in CHASEABLE_STATUSES
        else f"{status}, and PayPal reminds only SENT, UNPAID and PARTIALLY_PAID invoices",
        f"invoice is {status} — nothing to chase",
    ))
    due_ok = money(invoice.due_amount) > 0
    rules.append((
        "balance",
        due_ok,
        f"{money_text(invoice.due_amount, invoice.currency)} still due" if due_ok else "nothing due",
        "nothing due",
    ))
    if stage is not None:
        overdue_detail = f"{_days(days_overdue)} overdue → {stage.key} stage ({_window(stage)})"
    elif invoice.due_date is None:
        overdue_detail = "no due date, so never overdue"
    else:
        overdue_detail = f"not overdue yet (due {_on(invoice.due_date)})"
    rules.append(("overdue", stage is not None, overdue_detail, "not overdue"))
    rules.append((
        "max_reminders",
        sent_count < MAX_REMINDERS,
        f"{sent_count} of {MAX_REMINDERS} reminders sent; this would be the {_ordinal(sent_count + 1)}"
        if sent_count < MAX_REMINDERS
        else f"{sent_count} of {MAX_REMINDERS} reminders sent: the hard cap",
        "max reminders reached — time for a phone call or collections",
    ))
    if days_since is None:
        cap_ok, cap_detail, cap_reason = True, "no reminder sent yet", ""
    else:
        cap_ok = days_since >= MIN_DAYS_BETWEEN_REMINDERS
        wait = MIN_DAYS_BETWEEN_REMINDERS - max(days_since, 0)
        cap_detail = (
            f"last reminder {_ago(days_since)} ({_on(last_on)}); the cap is {_days(MIN_DAYS_BETWEEN_REMINDERS)}"
            if cap_ok
            else f"last reminder {_ago(days_since)}; next allowed {_on(cap_until)}"
        )
        cap_reason = f"reminded {_ago(days_since)} — next nudge allowed in {_days(wait)}"
    rules.append(("frequency_cap", cap_ok, cap_detail, cap_reason))
    if quiet is None:
        snooze_detail, snooze_reason = "not skipped", ""
    elif snoozed:
        snooze_detail = f"you skipped it {_ago(quiet)}; quiet until {_on(snooze_until)}"
        snooze_reason = (
            f"skipped {_ago(quiet)} — next nudge allowed in "
            f"{_days(MIN_DAYS_BETWEEN_REMINDERS - max(quiet, 0))}"
        )
    else:
        snooze_detail, snooze_reason = f"skipped {_ago(quiet)}; the quiet window has passed", ""
    rules.append(("snooze", not snoozed, snooze_detail, snooze_reason))

    checks: list[Check] = []
    stop: Optional[str] = None
    reason = ""
    for rule, ok, detail, stop_reason in rules:
        if stop is not None:
            checks.append(Check(rule, None, f"not reached: {detail}"))
            continue
        checks.append(Check(rule, ok, detail))
        if not ok:
            stop, reason = rule, stop_reason
    remind = stop is None
    if remind:
        assert stage is not None  # the overdue rule passed
        reason = (
            f"{_days(days_overdue)} overdue — {_ordinal(sent_count + 1)} nudge, "
            f"{stage.key} stage"
        )

    if stop in ("status", "balance", "max_reminders"):
        next_eligible: Optional[date] = None  # no date will make a reminder due
    elif stage is None and invoice.due_date is None:
        next_eligible = None
    else:
        candidates = [today]
        if stage is None:  # first overdue day
            candidates.append(invoice.due_date + timedelta(days=1))
        if cap_until is not None:
            candidates.append(cap_until)
        if snoozed and snooze_until is not None:
            candidates.append(snooze_until)
        next_eligible = max(candidates)

    return Decision(
        invoice_id=invoice.id,
        remind=remind,
        reason=reason,
        stop=stop,
        status=status,
        days_overdue=days_overdue,
        stage=stage.key if stage else None,
        stage_name=stage.name if stage else None,
        stage_window=_window(stage) if stage else None,
        reminders_sent=sent_count,
        max_reminders=MAX_REMINDERS,
        last_sent_on=last_on,
        days_since_last=days_since,
        min_days_between=MIN_DAYS_BETWEEN_REMINDERS,
        next_eligible_on=next_eligible,
        next_after_send_on=today + gap if remind and sent_count + 1 < MAX_REMINDERS else None,
        snoozed_until=snooze_until if snoozed else None,
        requires_approval=stage is not None and stage.key == "final",
        checks=tuple(checks),
    )


def should_remind(
    *,
    invoice: Invoice,
    days_overdue: int,
    sent_count: int,
    last_sent_at: datetime | None,
    today: date,
) -> tuple[bool, str]:
    """Decide whether this invoice deserves a reminder today.

    The :func:`decide` verdict as ``(ok, reason)``, without the snooze rule.
    Checks run in order of finality: invoice status, balance due,
    overdue-ness, the hard cap, then the frequency cap — so the reason always
    names the most fundamental block.

    Args:
        invoice: The invoice under consideration.
        days_overdue: Precomputed ``invoice.days_overdue(today)``, passed in
            so callers compute it once per invoice.
        sent_count: How many reminders have already been *sent* for this
            invoice.
        last_sent_at: When the most recent reminder went out (timezone-aware
            datetime), or ``None`` if none ever has. Only its calendar date
            is compared against ``today``.
        today: The business date to judge against (demo-clock aware).

    Returns:
        ``(True, reason)`` when a reminder should go out; the reason names
        the days overdue, the ordinal of the *upcoming* reminder, and the
        stage, e.g. ``"10 days overdue — 1st nudge, gentle stage"``.
        Otherwise ``(False, reason)`` with a human-readable explanation,
        e.g. ``"reminded 2 days ago — next nudge allowed in 2 days"``.
    """
    d = decide(
        invoice=invoice,
        days_overdue=days_overdue,
        sent_count=sent_count,
        last_sent_at=last_sent_at,
        today=today,
    )
    return d.remind, d.reason


def plan_book(
    invoices: list[Invoice],
    sent_stats: dict[str, dict],
    today: date,
    skipped: Optional[dict[str, datetime]] = None,
) -> tuple[list[dict], list[dict]]:
    """Today's chase plan, and the due invoices a pacing rule holds back.

    Args:
        invoices: The current invoice book, any statuses.
        sent_stats: Per-invoice reminder history mapping ``invoice.id`` to
            ``{"count": int, "last_sent_at": datetime | None}``. An invoice
            missing from the mapping has never been reminded.
        today: The business date to judge against.
        skipped: ``invoice.id`` -> when the user skipped its latest draft
            (see :func:`decide`'s ``skipped_at``).

    Returns:
        ``(queue, held)``. Both hold dicts with ``"invoice"``, ``"stage"``
        (the stage key), ``"reason"`` and ``"decision"`` (the
        :class:`Decision`), most urgent first: stage severity descending,
        then days overdue, then amount due. ``queue`` is every invoice that
        should be chased today; ``held`` every overdue, chaseable invoice
        the hard cap, the frequency cap or a skip holds back.
    """
    skipped = skipped or {}
    queue: list[tuple[tuple[int, int, Decimal], dict]] = []
    held: list[tuple[tuple[int, int, Decimal], dict]] = []
    for invoice in invoices:
        days = invoice.days_overdue(today)
        stats = sent_stats.get(invoice.id) or {}
        decision = decide(
            invoice=invoice,
            days_overdue=days,
            sent_count=int(stats.get("count", 0)),
            last_sent_at=stats.get("last_sent_at"),
            today=today,
            skipped_at=skipped.get(invoice.id),
        )
        if decision.stage is None:
            continue
        if decision.remind:
            bucket = queue
        elif decision.stop in _PACING_STOPS:
            bucket = held
        else:
            continue
        sort_key = (-_SEVERITY[decision.stage], -days, -Decimal(invoice.due_amount))
        bucket.append(
            (
                sort_key,
                {
                    "invoice": invoice,
                    "stage": decision.stage,
                    "reason": decision.reason,
                    "decision": decision,
                },
            )
        )
    queue.sort(key=lambda pair: pair[0])
    held.sort(key=lambda pair: pair[0])
    return [item for _, item in queue], [item for _, item in held]


def build_chase_queue(
    invoices: list[Invoice],
    sent_stats: dict[str, dict],
    today: date,
    skipped: Optional[dict[str, datetime]] = None,
) -> list[dict]:
    """Build today's chase plan, most urgent invoice first.

    Args:
        invoices: The current invoice book, any statuses; non-chaseable
            invoices are filtered out here.
        sent_stats: Per-invoice reminder history mapping ``invoice.id`` to
            ``{"count": int, "last_sent_at": datetime | None}``. An invoice
            missing from the mapping has never been reminded.
        today: The business date to judge against.
        skipped: Optional skip times (see :func:`plan_book`).

    Returns:
        One dict per invoice that should be chased today, each holding:

        - ``"invoice"``: the :class:`~billhound.core.models.Invoice` itself,
        - ``"stage"``: the stage *key* (``"gentle"``/``"firm"``/``"final"``),
        - ``"reason"``: the go-reason string from :func:`should_remind`,
        - ``"decision"``: the full :class:`Decision`.

        Sorted by stage severity descending (final before firm before
        gentle), then days overdue descending, then amount due descending.
    """
    return plan_book(invoices, sent_stats, today, skipped)[0]


def policy_summary() -> dict:
    """The locked policy itself, for the UI's tooltips and the README."""
    return {
        "stages": [
            {"key": s.key, "name": s.name, "days_min": s.days_min, "days_max": s.days_max}
            for s in STAGES
        ],
        "min_days_between": MIN_DAYS_BETWEEN_REMINDERS,
        "max_reminders": MAX_REMINDERS,
        "final_requires_approval": True,
        "rules": list(RULES),
    }
