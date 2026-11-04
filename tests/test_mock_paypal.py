"""The demo-mode PayPal simulator must enforce real PayPal lifecycle rules."""

from __future__ import annotations

import pytest

from billhound.core.clock import Clock
from billhound.core.models import (
    InvoiceDraftInput,
    InvoiceItem,
    STATUS_DRAFT,
    STATUS_MARKED_AS_PAID,
    STATUS_PAID,
    STATUS_PARTIALLY_PAID,
    STATUS_SENT,
)
from billhound.paypal.base import PayPalError
from billhound.paypal.mock import MockPayPal
from billhound.paypal.seed import seed_demo_data


@pytest.fixture()
def gw(tmp_path):
    return MockPayPal(tmp_path / "mock.db", Clock())


def draft(**kw) -> InvoiceDraftInput:
    base = dict(
        client_name="Acme",
        client_email="a@acme.test",
        items=[InvoiceItem(name="Work", quantity="2", unit_amount="100.00")],
        term_days=14,
    )
    base.update(kw)
    return InvoiceDraftInput(**base)


def test_create_computes_totals_and_due_date(gw):
    inv = gw.create_draft(draft())
    assert inv.status == STATUS_DRAFT
    assert inv.total == "200.00"
    assert inv.due_amount == "200.00"
    assert (inv.due_date - inv.issue_date).days == 14
    assert inv.pay_link is None


def test_send_lifecycle(gw):
    inv = gw.create_draft(draft())
    sent = gw.send(inv.id)
    assert sent.status == STATUS_SENT
    assert sent.pay_link
    with pytest.raises(PayPalError) as e:
        gw.send(inv.id)  # can't send twice
    assert e.value.name == "INVALID_INVOICE_STATUS"


def test_remind_requires_open_status(gw):
    inv = gw.create_draft(draft())
    with pytest.raises(PayPalError):
        gw.remind(inv.id, "s", "n")  # draft -> no
    gw.send(inv.id)
    gw.remind(inv.id, "s", "n")  # sent -> fine


def test_client_payment_vs_recorded_payment(gw):
    a = gw.send(gw.create_draft(draft()).id)
    b = gw.send(gw.create_draft(draft()).id)
    paid = gw.simulate_client_payment(a.id)
    assert paid.status == STATUS_PAID
    assert paid.due_amount == "0.00"
    assert paid.paid_at is not None
    recorded = gw.record_payment(b.id, "200.00", method="BANK_TRANSFER")
    assert recorded.status == STATUS_MARKED_AS_PAID


def test_partial_payment(gw):
    inv = gw.send(gw.create_draft(draft()).id)
    part = gw.simulate_client_payment(inv.id, fraction=0.5)
    assert part.status == STATUS_PARTIALLY_PAID
    assert part.due_amount == "100.00"
    done = gw.simulate_client_payment(inv.id, fraction=1.0)
    assert done.status == STATUS_PAID


def test_overpayment_rejected(gw):
    inv = gw.send(gw.create_draft(draft()).id)
    with pytest.raises(PayPalError) as e:
        gw.record_payment(inv.id, "999.00")
    assert e.value.name == "AMOUNT_EXCEEDS_DUE"


def test_cancel_and_delete_rules(gw):
    d = gw.create_draft(draft())
    gw.delete_draft(d.id)  # drafts can be deleted
    with pytest.raises(PayPalError):
        gw.get(d.id)

    s = gw.send(gw.create_draft(draft()).id)
    with pytest.raises(PayPalError):
        gw.delete_draft(s.id)  # sent invoices cannot be deleted
    gw.cancel(s.id)
    assert gw.get(s.id).status == "CANCELLED"
    with pytest.raises(PayPalError):
        gw.cancel(s.id)  # cancelling twice fails


def test_due_date_in_past_rejected(gw):
    from datetime import date

    with pytest.raises(PayPalError):
        gw.create_draft(draft(due_date=date(2020, 1, 1), term_days=None))


def test_duplicate_invoice_number_rejected(gw):
    gw.create_draft(draft(number="7777"))
    with pytest.raises(PayPalError) as e:
        gw.create_draft(draft(number="7777"))
    assert e.value.name == "DUPLICATE_INVOICE_NUMBER"


def test_unknown_invoice_404(gw):
    with pytest.raises(PayPalError) as e:
        gw.get("MOCK-NOPE")
    assert e.value.status_code == 404


def test_time_travel_affects_new_invoices(tmp_path):
    clock = Clock()
    gw = MockPayPal(tmp_path / "m.db", clock)
    before = gw.create_draft(draft())
    clock.advance(10)
    after = gw.create_draft(draft())
    assert (after.issue_date - before.issue_date).days == 10


def test_seed_data_is_coherent(tmp_path):
    clock = Clock()
    gw = MockPayPal(tmp_path / "m.db", clock)
    n = seed_demo_data(gw, clock)
    invoices = gw.list_invoices()
    assert len(invoices) == n == 10

    today = clock.today()
    overdue = [i for i in invoices if i.days_overdue(today) > 0]
    assert len(overdue) == 3  # Acme x1, Nimbus x2
    paid = [i for i in invoices if i.status == STATUS_PAID]
    assert len(paid) == 5
    assert all(i.paid_at is not None for i in paid)

    # Counter continues after seeds
    nxt = gw.create_draft(draft())
    assert nxt.number == "1011"
