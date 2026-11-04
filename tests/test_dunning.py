"""Dunning policy: stage boundaries, caps, reason strings, queue ordering."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pytest

from billhound.core.dunning import (
    MAX_REMINDERS,
    STAGES,
    build_chase_queue,
    should_remind,
    stage_for,
)
from billhound.core.models import Invoice

from .conftest import make_invoice

TODAY = date(2026, 11, 3)


def overdue_invoice(
    days: int, *, id: str = "INV-1", status: str = "SENT", total: str = "800.00"
) -> Invoice:
    """An invoice exactly `days` days overdue as of TODAY."""
    return make_invoice(
        id=id, status=status, total=total, due_date=TODAY - timedelta(days=days)
    )


def sent_at(days_ago: int, hour: int = 9) -> datetime:
    """A timezone-aware (UTC) send timestamp `days_ago` days before TODAY."""
    return datetime.combine(
        TODAY - timedelta(days=days_ago), time(hour), tzinfo=timezone.utc
    )


# ------------------------------------------------------------------ stages --
def test_stage_ladder_is_locked():
    assert [s.key for s in STAGES] == ["gentle", "firm", "final"]
    assert [s.name for s in STAGES] == ["Gentle nudge", "Firm reminder", "Final notice"]
    assert STAGES[-1].days_max is None


@pytest.mark.parametrize(
    ("days", "expected_key"),
    [
        (0, None),
        (1, "gentle"),
        (14, "gentle"),
        (15, "firm"),
        (30, "firm"),
        (31, "final"),
        (400, "final"),
    ],
)
def test_stage_for_boundaries(days, expected_key):
    stage = stage_for(days)
    assert (stage.key if stage else None) == expected_key


# ----------------------------------------------------------- should_remind --
@pytest.mark.parametrize("status", ["PAID", "DRAFT", "CANCELLED"])
def test_non_open_invoices_are_never_chased(status):
    inv = make_invoice(id=f"INV-{status}", status=status, due_date=TODAY - timedelta(days=10))
    ok, reason = should_remind(
        invoice=inv,
        days_overdue=inv.days_overdue(TODAY),  # 0 for non-open statuses
        sent_count=0,
        last_sent_at=None,
        today=TODAY,
    )
    assert ok is False
    assert status in reason
    assert "nothing to chase" in reason


def test_zero_days_overdue_is_blocked():
    inv = overdue_invoice(0)  # due today — not overdue yet
    ok, reason = should_remind(
        invoice=inv, days_overdue=0, sent_count=0, last_sent_at=None, today=TODAY
    )
    assert ok is False
    assert reason == "not overdue"


def test_frequency_cap_blocks_a_recent_reminder():
    inv = overdue_invoice(10)
    ok, reason = should_remind(
        invoice=inv,
        days_overdue=10,
        sent_count=1,
        last_sent_at=sent_at(days_ago=2),
        today=TODAY,
    )
    assert ok is False
    assert "2 days ago" in reason
    assert "in 2 days" in reason  # when the next nudge becomes allowed


def test_frequency_cap_allows_after_exactly_four_days():
    inv = overdue_invoice(10)
    ok, _ = should_remind(
        invoice=inv,
        days_overdue=10,
        sent_count=1,
        last_sent_at=sent_at(days_ago=4),
        today=TODAY,
    )
    assert ok is True


def test_never_reminded_means_no_frequency_cap():
    inv = overdue_invoice(10)
    ok, _ = should_remind(
        invoice=inv, days_overdue=10, sent_count=0, last_sent_at=None, today=TODAY
    )
    assert ok is True


def test_hard_cap_at_five_reminders():
    inv = overdue_invoice(20)
    ok, reason = should_remind(
        invoice=inv,
        days_overdue=20,
        sent_count=MAX_REMINDERS,
        last_sent_at=sent_at(days_ago=30),
        today=TODAY,
    )
    assert ok is False
    assert reason == "max reminders reached — time for a phone call or collections"


def test_fifth_reminder_is_still_allowed():
    inv = overdue_invoice(20)
    ok, reason = should_remind(
        invoice=inv,
        days_overdue=20,
        sent_count=4,
        last_sent_at=sent_at(days_ago=10),
        today=TODAY,
    )
    assert ok is True
    assert "5th" in reason


def test_go_reason_names_days_ordinal_and_stage():
    inv = overdue_invoice(10)
    ok, reason = should_remind(
        invoice=inv, days_overdue=10, sent_count=0, last_sent_at=None, today=TODAY
    )
    assert ok is True
    assert "10 days overdue" in reason
    assert "1st" in reason
    assert "gentle" in reason


def test_go_reason_ordinal_counts_the_upcoming_reminder():
    inv = overdue_invoice(10)
    ok, reason = should_remind(
        invoice=inv,
        days_overdue=10,
        sent_count=1,
        last_sent_at=sent_at(days_ago=10),
        today=TODAY,
    )
    assert ok is True
    assert "2nd" in reason


def test_timezone_aware_last_sent_compares_by_calendar_date():
    # Sent 23:59 UTC four calendar days ago: fewer than 96 hours have
    # elapsed, but four full *dates* have — the cap compares dates.
    inv = overdue_invoice(10)
    last = datetime.combine(
        TODAY - timedelta(days=4), time(23, 59), tzinfo=timezone.utc
    )
    ok, _ = should_remind(
        invoice=inv, days_overdue=10, sent_count=1, last_sent_at=last, today=TODAY
    )
    assert ok is True


# -------------------------------------------------------- build_chase_queue --
def test_chase_queue_orders_by_severity_then_days_then_amount():
    book = [
        overdue_invoice(5, id="inv-gentle", total="100.00"),
        overdue_invoice(20, id="inv-firm", total="50.00"),
        overdue_invoice(40, id="inv-final-40", total="900.00"),
        overdue_invoice(35, id="inv-final-35", total="2000.00"),
        make_invoice(id="inv-paid", status="PAID", due_date=TODAY - timedelta(days=60)),
        make_invoice(id="inv-current", status="SENT", due_date=TODAY + timedelta(days=10)),
    ]
    queue = build_chase_queue(book, {}, TODAY)

    # Within the final stage, more days overdue wins even against a bigger
    # amount: 40d/$900 outranks 35d/$2000.
    assert [item["invoice"].id for item in queue] == [
        "inv-final-40",
        "inv-final-35",
        "inv-firm",
        "inv-gentle",
    ]
    assert [item["stage"] for item in queue] == ["final", "final", "firm", "gentle"]
    assert queue[0]["invoice"] is book[2]  # the Invoice objects themselves
    assert all(item["reason"] for item in queue)


def test_chase_queue_breaks_same_stage_same_days_ties_by_amount():
    book = [
        overdue_invoice(20, id="inv-small", total="50.00"),
        overdue_invoice(20, id="inv-big", total="1500.00"),
    ]
    queue = build_chase_queue(book, {}, TODAY)
    assert [item["invoice"].id for item in queue] == ["inv-big", "inv-small"]


def test_chase_queue_excludes_capped_invoices():
    book = [
        overdue_invoice(40, id="inv-maxed", total="900.00"),
        overdue_invoice(20, id="inv-recent", total="300.00"),
        overdue_invoice(10, id="inv-fresh", total="100.00"),
    ]
    stats = {
        "inv-maxed": {"count": 5, "last_sent_at": sent_at(days_ago=30)},  # hard cap
        "inv-recent": {"count": 2, "last_sent_at": sent_at(days_ago=1)},  # frequency cap
        # inv-fresh: missing from stats = never reminded
    }
    queue = build_chase_queue(book, stats, TODAY)
    assert [item["invoice"].id for item in queue] == ["inv-fresh"]
