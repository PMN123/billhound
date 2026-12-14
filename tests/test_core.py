"""Core layer: models, config, clock, risk, store aggregates."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from billhound.config import load_settings
from billhound.core.clock import Clock
from billhound.core.models import ReminderDraft, fmt_money, money
from billhound.core.risk import grade_for, score_client

from .conftest import make_invoice


# ----------------------------------------------------------------- config --
def test_zero_config_runs_demo_mode():
    s = load_settings({})
    assert s.mode == "demo"
    assert s.ai_provider == "deterministic"


def test_auto_mode_prefers_sandbox_when_creds_present():
    s = load_settings({"PAYPAL_CLIENT_ID": "x", "PAYPAL_CLIENT_SECRET": "y"})
    assert s.mode == "sandbox"


def test_sandbox_mode_without_creds_is_an_error():
    with pytest.raises(RuntimeError):
        load_settings({"BILLHOUND_MODE": "sandbox"})


def test_live_api_base_is_refused():
    for live in (
        "https://api-m.paypal.com",
        "https://api.paypal.com",
        "https://API-M.PAYPAL.COM/",
        "https://paypal.com",
    ):
        with pytest.raises(RuntimeError, match="LIVE"):
            load_settings({"PAYPAL_API_BASE": live})
    # Sandbox and non-PayPal hosts (local test servers) stay allowed.
    assert load_settings({"PAYPAL_API_BASE": "https://api-m.sandbox.paypal.com"})
    assert load_settings({"PAYPAL_API_BASE": "http://localhost:9999"})


def test_demo_mode_wins_even_with_creds():
    s = load_settings(
        {"BILLHOUND_MODE": "demo", "PAYPAL_CLIENT_ID": "x", "PAYPAL_CLIENT_SECRET": "y"}
    )
    assert s.mode == "demo"


# ----------------------------------------------------------------- models --
def test_money_normalization():
    assert fmt_money("800") == "800.00"
    assert money("12.345") == Decimal("12.34") or money("12.345") == Decimal("12.35")
    with pytest.raises(ValueError):
        money("eight hundred")


def test_hostile_item_inputs_rejected():
    from pydantic import ValidationError

    from billhound.core.models import InvoiceDraftInput, InvoiceItem

    for bad_qty in ("inf", "nan", "-3", "0", "9999999999", "abc", "2 hrs", ""):
        with pytest.raises(ValidationError):
            InvoiceItem(name="x", quantity=bad_qty, unit_amount="10.00")
    for bad_amount in ("inf", "nan", "-50.00", "lots"):
        with pytest.raises(ValidationError):
            InvoiceItem(name="x", quantity="1", unit_amount=bad_amount)
    with pytest.raises(ValidationError):
        InvoiceDraftInput(
            client_name="A", client_email="a@b.test", currency="DOLLARS",
            items=[InvoiceItem(name="x", quantity="1", unit_amount="1.00")],
        )
    ok = InvoiceDraftInput(
        client_name="A", client_email="a@b.test", currency="usd",
        items=[InvoiceItem(name="x", quantity="1", unit_amount="1.00")],
    )
    assert ok.currency == "USD"


def test_days_overdue():
    inv = make_invoice(due_date=date(2026, 10, 15))
    assert inv.days_overdue(date(2026, 10, 10)) == 0
    assert inv.days_overdue(date(2026, 10, 15)) == 0
    assert inv.days_overdue(date(2026, 10, 20)) == 5
    paid = make_invoice(status="PAID")
    assert paid.days_overdue(date(2026, 12, 31)) == 0


# ------------------------------------------------------------------ clock --
def test_clock_advance_and_reset():
    c = Clock()
    base = c.today()
    c.advance(10)
    assert (c.today() - base).days in (10, 11)  # midnight boundary tolerance
    with pytest.raises(ValueError):
        c.advance(-1)
    c.reset()
    assert c.offset_days == 0


# ------------------------------------------------------------------- risk --
def test_risk_unknown_client_is_b():
    s = score_client(
        settled_count=0,
        late_ratio=0,
        avg_days_late=0,
        overdue_outstanding=Decimal("0"),
        total_billed=Decimal("0"),
        open_reminder_count=0,
    )
    assert s == 75
    assert grade_for(s) == "B"


def test_risk_good_payer_is_a():
    s = score_client(
        settled_count=5,
        late_ratio=0.0,
        avg_days_late=0.0,
        overdue_outstanding=Decimal("0"),
        total_billed=Decimal("5000"),
        open_reminder_count=0,
    )
    assert s == 100
    assert grade_for(s) == "A"


def test_risk_chronic_late_payer_is_f():
    s = score_client(
        settled_count=4,
        late_ratio=1.0,
        avg_days_late=25,
        overdue_outstanding=Decimal("900"),
        total_billed=Decimal("1000"),
        open_reminder_count=3,
    )
    assert grade_for(s) == "F"


def test_risk_is_bounded():
    s = score_client(
        settled_count=10,
        late_ratio=1.0,
        avg_days_late=400,
        overdue_outstanding=Decimal("1"),
        total_billed=Decimal("0"),
        open_reminder_count=99,
    )
    assert 0 <= s <= 100


# ------------------------------------------------------------------ store --
def test_store_roundtrip_and_stats(store, utc):
    today = date(2026, 11, 3)
    paid = make_invoice(
        id="P1", number="0001", status="PAID",
        issue_date=date(2026, 10, 1), due_date=date(2026, 10, 15),
        paid_at=utc(2026, 10, 20),
    )
    open_inv = make_invoice(
        id="O1", number="0002", status="SENT", total="500.00",
        issue_date=date(2026, 10, 10), due_date=date(2026, 11, 1),
    )
    store.upsert_invoices([paid, open_inv])

    stats = store.stats(today)
    assert stats["outstanding"] == "500.00"
    assert stats["overdue_count"] == 1
    assert stats["aging_buckets"]["1-7"] == "500.00"
    assert stats["collected_30d"] == "800.00"

    clients = store.client_stats(today)
    assert len(clients) == 1
    c = clients[0]
    assert c.invoice_count == 2
    assert c.paid_count == 1
    assert c.late_ratio == 1.0  # the settled one was 5 days late
    # Exact: Laplace smoothing over one late payment (n+2) lands on B/70; an
    # n+1 denominator would give C/65, no smoothing lower still.
    assert (c.grade, c.score) == ("B", 70)


def test_store_reminder_lifecycle(store):
    r = store.add_reminder(
        ReminderDraft(
            invoice_id="O1", invoice_number="0002", stage="gentle",
            tone="friendly", subject="s", note="n",
        )
    )
    assert r.id is not None
    assert len(store.reminders_by_status("pending")) == 1
    store.mark_reminder(r.id, "sent", sent=True)
    assert store.reminders_by_status("pending") == []
    got = store.get_reminder(r.id)
    assert got.status == "sent" and got.sent_at is not None
    assert store.sent_reminder_stats()["O1"]["count"] == 1


def test_store_prune_pending(store):
    store.add_reminder(
        ReminderDraft(invoice_id="X", invoice_number="9", stage="firm",
                      tone="neutral", subject="s", note="n")
    )
    store.prune_pending_reminders("X")
    assert store.reminders_by_status("pending") == []


def test_store_replace_all(store):
    store.upsert_invoices([make_invoice(id="A"), make_invoice(id="B", number="0002")])
    store.replace_all_invoices([make_invoice(id="C", number="0003")])
    assert [i.id for i in store.all_invoices()] == ["C"]
