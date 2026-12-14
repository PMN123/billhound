"""Risk scoring and the store aggregates that feed it.

Covers the unknown-client prior, the Laplace shrink's sample size, what
counts as billed, and which open balances count as overdue (payment pending
review and $0.00 balances stay open but are never overdue).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

from billhound.core.models import ReminderDraft, money
from billhound.core.risk import UNKNOWN_CLIENT_SCORE, grade_for, score_client

from .conftest import make_invoice

TODAY = date(2026, 11, 3)


def _score(**overrides) -> int:
    """score_client with a clean, history-free client as the baseline."""
    args = dict(
        settled_count=0,
        late_ratio=0.0,
        avg_days_late=0.0,
        overdue_outstanding=Decimal("0"),
        total_billed=Decimal("0"),
        open_reminder_count=0,
    )
    args.update(overrides)
    return score_client(**args)


def _paid(id: str, *, due_date: date | None, paid_on: date, total: str = "100.00"):
    return make_invoice(
        id=id,
        number=id,
        status="PAID",
        total=total,
        due_amount="0.00",
        issue_date=date(2026, 9, 1),
        due_date=due_date,
        paid_at=datetime.combine(paid_on, time(12), tzinfo=timezone.utc),
    )


def _only_client(store, today: date = TODAY):
    clients = store.client_stats(today)
    assert len(clients) == 1
    return clients[0]


def _send_reminder(store, invoice_id: str) -> None:
    rem = store.add_reminder(
        ReminderDraft(
            invoice_id=invoice_id, invoice_number=invoice_id, stage="firm",
            tone="neutral", subject="s", note="n",
        )
    )
    store.mark_reminder(rem.id, "sent", sent=True)


# ------------------------------------------------------- unknown clients --
def test_overdue_new_client_scores_below_a_current_one():
    current = _score(total_billed=Decimal("720"))
    assert current == UNKNOWN_CLIENT_SCORE == 75
    overdue = [
        _score(
            overdue_outstanding=Decimal("720"),
            total_billed=Decimal("720"),
            open_reminder_count=n,
        )
        for n in range(6)
    ]
    # Exposure and nagging come off the 75 prior, never off 100.
    assert overdue == [55, 53, 51, 49, 47, 45]
    assert grade_for(overdue[0]) == "C"


def test_partly_overdue_new_client_cannot_outscore_a_current_one():
    # Two $720 invoices, one of them overdue: used to score 90 (A).
    s = _score(overdue_outstanding=Decimal("720"), total_billed=Decimal("1440"))
    assert s == 65
    assert grade_for(s) == "C"
    for share in range(0, 101, 5):
        for reminders in range(0, 7):
            assert _score(
                overdue_outstanding=Decimal(share),
                total_billed=Decimal("100"),
                open_reminder_count=reminders,
            ) <= UNKNOWN_CLIENT_SCORE


def test_new_client_score_drops_when_its_first_invoice_goes_overdue(store):
    due = date(2026, 11, 1)
    store.upsert_invoices(
        [make_invoice(total="720.00", issue_date=date(2026, 10, 18), due_date=due)]
    )
    on_time = _only_client(store, due)
    late = _only_client(store, due + timedelta(days=2))
    assert (on_time.score, on_time.grade) == (75, "B")
    assert (late.score, late.grade) == (55, "C")


# ------------------------------------------------------ Laplace smoothing --
def test_ratio_sample_sets_the_smoothing_denominator():
    one_late = dict(late_ratio=1.0, avg_days_late=10.0)
    assert _score(settled_count=1, **one_late) == 65
    # Three more settled invoices that the ratio never measured must not
    # amplify it (they used to drag this to 55).
    assert _score(settled_count=4, ratio_sample=1, **one_late) == 65
    # Without ratio_sample the whole settled history is the sample.
    assert _score(settled_count=4, **one_late) == 55


def test_undated_paid_invoices_do_not_lower_the_score(store):
    store.upsert_invoices([_paid("L", due_date=date(2026, 10, 10), paid_on=date(2026, 10, 20))])
    alone = _only_client(store)
    assert alone.score == 65

    store.upsert_invoices(
        [_paid(f"U{n}", due_date=None, paid_on=date(2026, 10, 20)) for n in range(3)]
    )
    with_undated = _only_client(store)
    assert with_undated.paid_count == 4
    assert with_undated.late_ratio == 1.0  # still measured over the dated one
    assert with_undated.score == alone.score


def test_undated_paid_history_is_not_an_unknown_client(store):
    store.upsert_invoices(
        [_paid(f"U{n}", due_date=None, paid_on=date(2026, 10, 20)) for n in range(3)]
    )
    c = _only_client(store)
    assert (c.score, c.grade) == (100, "A")


# ------------------------------------------------------- what is billed --
def test_unbilled_paperwork_does_not_dilute_exposure(store):
    store.upsert_invoices(
        [
            _paid("P1", due_date=date(2026, 10, 10), paid_on=date(2026, 10, 5)),
            make_invoice(id="O1", number="O1", total="100.00", due_date=date(2026, 10, 20)),
        ]
    )
    before = _only_client(store)
    assert before.score == 90  # $100 of $200 billed is overdue: -10

    store.upsert_invoices(
        [
            make_invoice(id="D1", number="D1", status="DRAFT", total="10000.00"),
            make_invoice(id="S1", number="S1", status="SCHEDULED", total="10000.00"),
            make_invoice(
                id="C1", number="C1", status="CANCELLED", total="10000.00", due_amount="0.00"
            ),
            make_invoice(
                id="R1", number="R1", status="REFUNDED", total="10000.00", due_amount="0.00"
            ),
        ]
    )
    after = _only_client(store)
    assert after.invoice_count == 6
    assert after.score == before.score

    # Real billing still counts: a paid $10,000 invoice shrinks the share.
    store.upsert_invoices(
        [_paid("P2", due_date=date(2026, 10, 10), paid_on=date(2026, 10, 5), total="10000.00")]
    )
    assert _only_client(store).score == 100


# ------------------------------------------- open, but nothing to chase --
def test_payment_pending_counts_as_open_balance_but_not_overdue(store):
    store.upsert_invoices(
        [
            _paid("P1", due_date=date(2026, 10, 10), paid_on=date(2026, 10, 5), total="500.00"),
            make_invoice(
                id="PP", number="PP", status="PAYMENT_PENDING", total="500.00",
                due_date=date(2026, 10, 20),
            ),
        ]
    )
    _send_reminder(store, "PP")  # sent while it was still unpaid

    stats = store.stats(TODAY)
    assert stats["outstanding"] == "500.00"
    assert stats["open_count"] == 1
    assert stats["overdue_amount"] == "0.00"
    assert stats["overdue_count"] == 0
    assert stats["aging_buckets"]["current"] == "500.00"

    c = _only_client(store)
    assert c.outstanding == "500.00"
    assert c.open_count == 1
    # No overdue exposure and no nag penalty (it used to score 88 here).
    assert (c.score, c.grade) == (100, "A")


def test_zero_balance_open_invoice_is_not_overdue(store):
    store.upsert_invoices([make_invoice(total="0.00", due_date=date(2026, 10, 20))])
    _send_reminder(store, "INV-1")

    stats = store.stats(TODAY)
    assert stats["overdue_count"] == 0
    assert stats["overdue_amount"] == "0.00"
    assert stats["open_count"] == 1

    c = _only_client(store)
    assert c.score == UNKNOWN_CLIENT_SCORE  # no nag penalty for a $0.00 chase


def test_aging_buckets_add_up_to_outstanding_and_overdue(store):
    store.upsert_invoices(
        [
            make_invoice(id="A", number="A", total="100.00", due_date=TODAY + timedelta(days=5)),
            make_invoice(id="B", number="B", total="200.00", due_date=TODAY - timedelta(days=3)),
            make_invoice(
                id="C", number="C", status="PARTIALLY_PAID", total="900.00",
                due_amount="400.00", due_date=TODAY - timedelta(days=30),
            ),
            make_invoice(
                id="D", number="D", status="UNPAID", total="800.00",
                due_date=TODAY - timedelta(days=50),
            ),
            make_invoice(
                id="E", number="E", status="PAYMENT_PENDING", total="1600.00",
                due_date=TODAY - timedelta(days=10),
            ),
            make_invoice(id="F", number="F", total="0.00", due_date=TODAY - timedelta(days=10)),
        ]
    )
    stats = store.stats(TODAY)
    buckets = {k: money(v) for k, v in stats["aging_buckets"].items()}
    assert sum(buckets.values()) == money(stats["outstanding"]) == Decimal("3100.00")
    overdue_buckets = sum(v for k, v in buckets.items() if k != "current")
    assert overdue_buckets == money(stats["overdue_amount"]) == Decimal("1400.00")
    assert stats["overdue_count"] == 3  # B, C and D; not the pending E or the $0.00 F
    assert stats["aging_buckets"] == {
        "current": "1700.00",  # A, plus E's pending payment
        "1-7": "200.00",
        "8-21": "0.00",
        "22-45": "400.00",
        "46+": "800.00",
    }
