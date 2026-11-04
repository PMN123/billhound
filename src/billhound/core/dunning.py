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
- Only invoices whose status is in
  :data:`billhound.core.models.OPEN_STATUSES` *and* that are at least one
  full day overdue are chased. Everything else is skipped with a
  human-readable reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from .models import Invoice, OPEN_STATUSES

__all__ = [
    "MAX_REMINDERS",
    "MIN_DAYS_BETWEEN_REMINDERS",
    "STAGES",
    "Stage",
    "build_chase_queue",
    "should_remind",
    "stage_for",
]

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


def should_remind(
    *,
    invoice: Invoice,
    days_overdue: int,
    sent_count: int,
    last_sent_at: datetime | None,
    today: date,
) -> tuple[bool, str]:
    """Decide whether this invoice deserves a reminder today.

    Checks run in order of finality: invoice status, overdue-ness, the hard
    cap, then the frequency cap — so the reason always names the most
    fundamental block.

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
    if invoice.status not in OPEN_STATUSES:
        return False, f"invoice is {invoice.status} — nothing to chase"
    if days_overdue < 1:
        return False, "not overdue"
    if sent_count >= MAX_REMINDERS:
        return False, "max reminders reached — time for a phone call or collections"
    if last_sent_at is not None:
        days_since = (today - last_sent_at.date()).days
        if days_since < MIN_DAYS_BETWEEN_REMINDERS:
            wait = MIN_DAYS_BETWEEN_REMINDERS - max(days_since, 0)
            ago = "today" if days_since <= 0 else f"{_days(days_since)} ago"
            return False, f"reminded {ago} — next nudge allowed in {_days(wait)}"

    stage = stage_for(days_overdue)
    if stage is None:  # defensive: unreachable after the days_overdue guard
        return False, "not overdue"
    return (
        True,
        f"{_days(days_overdue)} overdue — {_ordinal(sent_count + 1)} nudge, "
        f"{stage.key} stage",
    )


def build_chase_queue(
    invoices: list[Invoice],
    sent_stats: dict[str, dict],
    today: date,
) -> list[dict]:
    """Build today's chase plan, most urgent invoice first.

    Args:
        invoices: The current invoice book, any statuses; non-chaseable
            invoices are filtered out here.
        sent_stats: Per-invoice reminder history mapping ``invoice.id`` to
            ``{"count": int, "last_sent_at": datetime | None}``. An invoice
            missing from the mapping has never been reminded.
        today: The business date to judge against.

    Returns:
        One dict per invoice that should be chased today, each holding:

        - ``"invoice"``: the :class:`~billhound.core.models.Invoice` itself,
        - ``"stage"``: the stage *key* (``"gentle"``/``"firm"``/``"final"``),
        - ``"reason"``: the go-reason string from :func:`should_remind`.

        Sorted by stage severity descending (final before firm before
        gentle), then days overdue descending, then amount due descending.
    """
    decorated: list[tuple[tuple[int, int, Decimal], dict]] = []
    for invoice in invoices:
        days = invoice.days_overdue(today)
        stats = sent_stats.get(invoice.id) or {}
        ok, reason = should_remind(
            invoice=invoice,
            days_overdue=days,
            sent_count=int(stats.get("count", 0)),
            last_sent_at=stats.get("last_sent_at"),
            today=today,
        )
        stage = stage_for(days)
        if not ok or stage is None:
            continue
        sort_key = (-_SEVERITY[stage.key], -days, -Decimal(invoice.due_amount))
        decorated.append(
            (sort_key, {"invoice": invoice, "stage": stage.key, "reason": reason})
        )
    decorated.sort(key=lambda pair: pair[0])
    return [item for _, item in decorated]
