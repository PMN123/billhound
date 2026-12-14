"""Dunning policy: stage boundaries, caps, reason strings, queue ordering."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone

import pytest

from billhound.core.dunning import (
    CHASEABLE_STATUSES,
    MAX_REMINDERS,
    MIN_DAYS_BETWEEN_REMINDERS,
    RULES,
    STAGES,
    build_chase_queue,
    decide,
    is_chaseable,
    plan_book,
    policy_summary,
    should_remind,
    stage_for,
)
from billhound.core.models import OPEN_STATUSES, Invoice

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


def test_chaseable_statuses_are_open_ones_minus_payment_pending():
    assert CHASEABLE_STATUSES == {"SENT", "UNPAID", "PARTIALLY_PAID"}
    assert CHASEABLE_STATUSES < OPEN_STATUSES
    assert OPEN_STATUSES - CHASEABLE_STATUSES == {"PAYMENT_PENDING"}


def test_payment_pending_is_never_chased():
    # The payer has paid and PayPal is reviewing it: the invoice is still
    # open (and past due by date), but there is nobody to chase.
    inv = make_invoice(status="PAYMENT_PENDING", due_date=TODAY - timedelta(days=15))
    assert inv.days_overdue(TODAY) == 15
    assert is_chaseable(inv) is False
    ok, reason = should_remind(
        invoice=inv, days_overdue=15, sent_count=0, last_sent_at=None, today=TODAY
    )
    assert ok is False
    assert reason == "invoice is PAYMENT_PENDING — nothing to chase"


@pytest.mark.parametrize(
    ("total", "due_amount"),
    [("0.00", "0.00"), ("800.00", "0.00")],
    ids=["zero-total", "zero-balance"],
)
def test_nothing_due_is_never_chased(total, due_amount):
    inv = make_invoice(total=total, due_amount=due_amount, due_date=TODAY - timedelta(days=10))
    assert is_chaseable(inv) is False
    ok, reason = should_remind(
        invoice=inv, days_overdue=10, sent_count=0, last_sent_at=None, today=TODAY
    )
    assert ok is False
    assert reason == "nothing due"


def test_partially_paid_balance_is_still_chased():
    inv = make_invoice(
        status="PARTIALLY_PAID",
        total="800.00",
        due_amount="300.00",
        due_date=TODAY - timedelta(days=10),
    )
    assert is_chaseable(inv) is True
    ok, reason = should_remind(
        invoice=inv, days_overdue=10, sent_count=0, last_sent_at=None, today=TODAY
    )
    assert ok is True
    assert reason == "10 days overdue — 1st nudge, gentle stage"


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


def test_frequency_cap_still_blocks_on_day_three():
    inv = overdue_invoice(10)
    ok, reason = should_remind(
        invoice=inv,
        days_overdue=10,
        sent_count=1,
        last_sent_at=sent_at(days_ago=3),
        today=TODAY,
    )
    assert ok is False
    assert reason == "reminded 3 days ago — next nudge allowed in 1 day"


def test_frequency_cap_blocks_a_second_nudge_the_same_day():
    inv = overdue_invoice(10)
    ok, reason = should_remind(
        invoice=inv,
        days_overdue=10,
        sent_count=1,
        last_sent_at=sent_at(days_ago=0),
        today=TODAY,
    )
    assert ok is False
    assert reason == "reminded today — next nudge allowed in 4 days"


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


def test_chase_queue_skips_payment_pending_and_zero_balances():
    book = [
        overdue_invoice(20, id="inv-sent"),
        overdue_invoice(20, id="inv-unpaid", status="UNPAID"),
        overdue_invoice(20, id="inv-pending", status="PAYMENT_PENDING"),
        make_invoice(
            id="inv-zero", total="0.00", due_date=TODAY - timedelta(days=20)
        ),
    ]
    queue = build_chase_queue(book, {}, TODAY)
    assert sorted(item["invoice"].id for item in queue) == ["inv-sent", "inv-unpaid"]


# ---------------------------------------------------------------- decide --
def _decide(days: int, *, sent: int = 0, last: datetime | None = None, skipped: datetime | None = None,
            status: str = "SENT", total: str = "800.00"):
    inv = overdue_invoice(days, status=status, total=total)
    return decide(invoice=inv, days_overdue=inv.days_overdue(TODAY), sent_count=sent,
                  last_sent_at=last, today=TODAY, skipped_at=skipped)


@pytest.mark.parametrize(
    ("days", "stage", "window", "locked"),
    [
        (1, "gentle", "1\u201314 days", False),
        (14, "gentle", "1\u201314 days", False),
        (15, "firm", "15\u201330 days", False),
        (30, "firm", "15\u201330 days", False),
        (31, "final", "31+ days", True),
    ],
)
def test_decision_matches_the_policy_table_at_stage_boundaries(days, stage, window, locked):
    d = _decide(days)
    assert (d.remind, d.stop, d.stage, d.stage_window) == (True, None, stage, window)
    assert d.days_overdue == days
    assert d.reason == f"{days} day{'s' if days != 1 else ''} overdue — 1st nudge, {stage} stage"
    # The final-notice lock: only a final notice needs a human, and autopilot
    # may send everything else that is due.
    assert d.requires_approval is locked
    assert d.autopilot_may_send is (not locked)
    assert [c.rule for c in d.checks] == list(RULES)
    assert all(c.ok is True for c in d.checks)
    assert d.next_eligible_on == TODAY
    assert d.next_after_send_on == TODAY + timedelta(days=MIN_DAYS_BETWEEN_REMINDERS)
    overdue = next(c for c in d.checks if c.rule == "overdue")
    assert overdue.detail == f"{days} day{'s' if days != 1 else ''} overdue → {stage} stage ({window})"


def test_decision_for_the_fifth_and_a_sixth_reminder():
    fifth = _decide(40, sent=MAX_REMINDERS - 1, last=sent_at(days_ago=9))
    assert fifth.remind and fifth.reason == "40 days overdue — 5th nudge, final stage"
    assert (fifth.reminders_sent, fifth.max_reminders) == (4, 5)
    assert fifth.next_after_send_on is None  # the last automated one: nothing comes after it
    cap = next(c for c in fifth.checks if c.rule == "max_reminders")
    assert cap.detail == "4 of 5 reminders sent; this would be the 5th"

    sixth = _decide(44, sent=MAX_REMINDERS, last=sent_at(days_ago=4))
    assert (sixth.remind, sixth.stop) == (False, "max_reminders")
    assert sixth.reason == "max reminders reached — time for a phone call or collections"
    assert sixth.next_eligible_on is None  # no date ever makes a 6th one due
    by_rule = {c.rule: c for c in sixth.checks}
    assert by_rule["max_reminders"].ok is False
    assert by_rule["max_reminders"].detail == "5 of 5 reminders sent: the hard cap"
    # Rules after the stop are not reached, as should_remind short-circuits.
    assert by_rule["frequency_cap"].ok is None and by_rule["snooze"].ok is None
    assert by_rule["frequency_cap"].detail.startswith("not reached: ")


def test_decision_frequency_cap_names_the_next_eligible_date():
    d = _decide(20, sent=1, last=sent_at(days_ago=1, hour=23))
    assert (d.remind, d.stop) == (False, "frequency_cap")
    assert d.reason == "reminded 1 day ago — next nudge allowed in 3 days"
    assert d.last_sent_on == TODAY - timedelta(days=1)
    assert d.days_since_last == 1
    assert d.next_eligible_on == TODAY + timedelta(days=3)
    assert d.next_after_send_on is None
    cap = next(c for c in d.checks if c.rule == "frequency_cap")
    assert (cap.ok, cap.detail) == (False, f"last reminder 1 day ago; next allowed {(TODAY + timedelta(days=3)):%b} {(TODAY + timedelta(days=3)).day}")
    # Once the gap has passed, the same invoice is due again.
    later = _decide(20, sent=1, last=sent_at(days_ago=MIN_DAYS_BETWEEN_REMINDERS))
    assert later.remind and later.reason == "20 days overdue — 2nd nudge, firm stage"
    gap = next(c for c in later.checks if c.rule == "frequency_cap")
    assert gap.ok is True and gap.detail.startswith("last reminder 4 days ago")


def test_decision_snooze_after_a_skip():
    skipped = sent_at(days_ago=1)
    d = _decide(10, skipped=skipped)
    assert (d.remind, d.stop) == (False, "snooze")
    assert d.reason == "skipped 1 day ago — next nudge allowed in 3 days"
    assert d.snoozed_until == TODAY + timedelta(days=3) == d.next_eligible_on
    # should_remind has no snooze rule: the skip lives in the app's reminder rows.
    assert should_remind(invoice=overdue_invoice(10), days_overdue=10, sent_count=0,
                         last_sent_at=None, today=TODAY) == (True, "10 days overdue — 1st nudge, gentle stage")
    expired = _decide(10, skipped=sent_at(days_ago=MIN_DAYS_BETWEEN_REMINDERS))
    assert expired.remind and expired.snoozed_until is None
    assert next(c for c in expired.checks if c.rule == "snooze").detail == "skipped 4 days ago; the quiet window has passed"


def test_decision_stops_on_status_balance_and_not_yet_due():
    paid = _decide(20, status="PAID")
    assert (paid.stop, paid.reason) == ("status", "invoice is PAID — nothing to chase")
    assert paid.next_eligible_on is None and paid.stage is None
    assert [c.ok for c in paid.checks] == [False, None, None, None, None, None]

    zero = _decide(20, total="0.00")
    assert (zero.stop, zero.reason, zero.next_eligible_on) == ("balance", "nothing due", None)

    upcoming = make_invoice(due_date=TODAY + timedelta(days=5))
    d = decide(invoice=upcoming, days_overdue=0, sent_count=0, last_sent_at=None, today=TODAY)
    assert (d.stop, d.reason) == ("overdue", "not overdue")
    assert d.next_eligible_on == TODAY + timedelta(days=6)  # its first overdue day
    no_due = make_invoice(due_date=None)
    assert decide(invoice=no_due, days_overdue=0, sent_count=0, last_sent_at=None,
                  today=TODAY).next_eligible_on is None


def test_should_remind_is_the_decision_verdict():
    cases = [
        dict(days=days, sent=sent, last=last, status=status)
        for days in (0, 1, 14, 15, 30, 31, 60)
        for sent in (0, 2, MAX_REMINDERS)
        for last in (None, sent_at(days_ago=0), sent_at(days_ago=3), sent_at(days_ago=4))
        for status in ("SENT", "PAYMENT_PENDING")
    ]
    for case in cases:
        inv = overdue_invoice(case["days"], status=case["status"])
        days = inv.days_overdue(TODAY)
        verdict = should_remind(invoice=inv, days_overdue=days, sent_count=case["sent"],
                                last_sent_at=case["last"], today=TODAY)
        d = decide(invoice=inv, days_overdue=days, sent_count=case["sent"],
                   last_sent_at=case["last"], today=TODAY)
        assert verdict == (d.remind, d.reason), case


def test_the_balance_rule_quotes_the_amount_as_people_read_it():
    balance = next(c for c in _decide(20, total="1750.00").checks if c.rule == "balance")
    assert (balance.ok, balance.detail) == (True, "$1,750.00 still due")  # the dashboard's grouping
    euro = overdue_invoice(20, total="1980.00")
    euro.currency = "EUR"
    d = decide(invoice=euro, days_overdue=20, sent_count=0, last_sent_at=None, today=TODAY)
    assert next(c for c in d.checks if c.rule == "balance").detail == "1,980.00 EUR still due"


def test_decision_serializes_for_the_chase_api():
    d = _decide(20, sent=1, last=sent_at(days_ago=6))
    out = d.to_dict()
    assert json.loads(json.dumps(out)) == out  # plain JSON all the way down
    assert out["last_sent_on"] == (TODAY - timedelta(days=6)).isoformat()
    assert out["next_after_send_on"] == (TODAY + timedelta(days=4)).isoformat()
    assert out["checks"][0] == {"rule": "status", "ok": True, "detail": "SENT, so PayPal can remind it"}
    assert {"remind", "reason", "stop", "stage", "stage_window", "reminders_sent", "max_reminders",
            "next_eligible_on", "requires_approval", "autopilot_may_send"} <= set(out)


def test_the_status_check_does_not_repeat_the_rule_name():
    # The chase card's tooltip prints every check as "<Rule>: <detail>"; a detail
    # that began with "status" read "Status: status SENT: ..." on camera.
    paid = make_invoice(id="inv-paid", status="PAID", due_date=TODAY - timedelta(days=20))
    expected = {
        "SENT": (True, "SENT, so PayPal can remind it"),
        "PAID": (False, "PAID, and PayPal reminds only SENT, UNPAID and PARTIALLY_PAID invoices"),
    }
    for inv in (overdue_invoice(20), paid):
        d = decide(invoice=inv, days_overdue=inv.days_overdue(TODAY), sent_count=0, last_sent_at=None, today=TODAY)
        status = next(c for c in d.checks if c.rule == "status")
        assert (status.ok, status.detail) == expected[inv.status]
        assert not status.detail.lower().startswith("status")


def test_plan_book_splits_due_from_held_back():
    book = [
        overdue_invoice(40, id="inv-final"),
        overdue_invoice(20, id="inv-capped"),
        overdue_invoice(18, id="inv-maxed"),
        overdue_invoice(10, id="inv-skipped"),
        overdue_invoice(5, id="inv-due"),
        make_invoice(id="inv-paid", status="PAID", due_date=TODAY - timedelta(days=60)),
        make_invoice(id="inv-current", due_date=TODAY + timedelta(days=3)),
    ]
    stats = {
        "inv-capped": {"count": 1, "last_sent_at": sent_at(days_ago=2)},
        "inv-maxed": {"count": MAX_REMINDERS, "last_sent_at": sent_at(days_ago=10)},
    }
    queue, held = plan_book(book, stats, TODAY, {"inv-skipped": sent_at(days_ago=0)})
    assert [i["invoice"].id for i in queue] == ["inv-final", "inv-due"]
    assert all(i["decision"].remind for i in queue)
    # Held: overdue and chaseable, stopped by a pacing rule; most urgent first.
    assert [(i["invoice"].id, i["decision"].stop) for i in held] == [
        ("inv-capped", "frequency_cap"), ("inv-maxed", "max_reminders"), ("inv-skipped", "snooze"),
    ]
    assert build_chase_queue(book, stats, TODAY, {"inv-skipped": sent_at(days_ago=0)}) == queue


def test_policy_summary_is_the_locked_policy():
    summary = policy_summary()
    assert [(s["key"], s["days_min"], s["days_max"]) for s in summary["stages"]] == [
        ("gentle", 1, 14), ("firm", 15, 30), ("final", 31, None)]
    assert (summary["min_days_between"], summary["max_reminders"]) == (4, 5)
    assert summary["final_requires_approval"] is True
    assert summary["rules"] == list(RULES)
