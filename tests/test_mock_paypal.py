"""The demo-mode PayPal simulator must enforce real PayPal lifecycle rules."""

from __future__ import annotations

import json

import httpx
import pytest

from billhound.core.clock import Clock
from billhound.core.models import (
    InvoiceDraftInput,
    InvoiceItem,
    STATUS_DRAFT,
    STATUS_MARKED_AS_PAID,
    STATUS_PAID,
    STATUS_PARTIALLY_PAID,
    STATUS_PAYMENT_PENDING,
    STATUS_SENT,
)
from billhound.paypal.base import PayPalError
from billhound.paypal.client import SandboxPayPal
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


def test_net_zero_is_due_today_and_no_terms_is_net_30(gw):
    # "net 0" in the review card sends term_days=0; it must not become NET-30.
    today = gw.create_draft(draft(term_days=0))
    assert today.due_date == today.issue_date
    default = gw.create_draft(draft(term_days=None))
    assert (default.due_date - default.issue_date).days == 30


def test_totals_round_half_up(gw):
    # 2.5 x $0.33 = $0.825 and 1.5 x $0.67 = $1.005: the review card previews
    # $0.83 and $1.01, so the invoice must not come out a cent lower.
    a = gw.create_draft(draft(items=[InvoiceItem(name="a", quantity="2.5", unit_amount="0.33")]))
    b = gw.create_draft(draft(items=[InvoiceItem(name="b", quantity="1.5", unit_amount="0.67")]))
    assert (a.total, b.total) == ("0.83", "1.01")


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


def test_remind_follows_paypal_remindable_statuses(gw):
    part = gw.send(gw.create_draft(draft()).id)
    gw.simulate_client_payment(part.id, fraction=0.5)
    gw.remind(part.id, "s", "n")  # PARTIALLY_PAID -> fine

    pending = gw.send(gw.create_draft(draft()).id)
    gw._put(pending.model_copy(update={"status": STATUS_PAYMENT_PENDING}))
    paid = gw.send(gw.create_draft(draft()).id)
    gw.simulate_client_payment(paid.id)
    for inv in (pending, paid):  # PayPal answers 422 for both
        with pytest.raises(PayPalError) as e:
            gw.remind(inv.id, "s", "n")
        assert e.value.name == "INVALID_INVOICE_STATUS"
        assert e.value.status_code == 422


def test_remind_writes_the_message_into_the_invoice_note(gw):
    # Mirrors SandboxPayPal.remind(): message on top, original note kept below
    # the same separator the client's full-replacement PUT uses.
    inv = gw.send(gw.create_draft(draft(note="Thanks for the project!")).id)
    gw.remind(inv.id, "Reminder: invoice", "Hi, invoice is now due.")
    assert gw.get(inv.id).note == "Hi, invoice is now due.\n\n———\nThanks for the project!"

    bare = gw.send(gw.create_draft(draft()).id)
    gw.remind(bare.id, "s", "Hi, invoice is now due.")
    assert gw.get(bare.id).note == "Hi, invoice is now due."
    assert gw.get(bare.id).status == STATUS_SENT  # the note write changes nothing else


def test_repeated_reminder_does_not_stack_copies(gw):
    # As in SandboxPayPal: a retry changes nothing, and a later reminder
    # replaces the earlier one above the merchant's own note.
    inv = gw.send(gw.create_draft(draft(note="Original")).id)
    gw.remind(inv.id, "s", "First nudge")
    gw.remind(inv.id, "s", "First nudge")  # e.g. a retry
    assert gw.get(inv.id).note == "First nudge\n\n———\nOriginal"
    gw.remind(inv.id, "s", "Second nudge")
    assert gw.get(inv.id).note == "Second nudge\n\n———\nOriginal"


def test_reminder_note_respects_paypal_4000_char_limit(gw):
    # As in SandboxPayPal: the merchant's note is never cut to make room; the
    # message is shortened instead, and a message on its own stops at 4000.
    inv = gw.send(gw.create_draft(draft(note="O" * 3000)).id)
    gw.remind(inv.id, "s", "M" * 1500)  # merged would be 4506 chars
    assert gw.get(inv.id).note == "M" * 993 + "…" + "\n\n———\n" + "O" * 3000
    assert len(gw.get(inv.id).note) == 4000
    gw.remind(inv.id, "s", "X" * 4500)
    assert gw.get(inv.id).note == "X" * 993 + "…" + "\n\n———\n" + "O" * 3000
    bare = gw.send(gw.create_draft(draft()).id)
    gw.remind(bare.id, "s", "X" * 4500)
    assert gw.get(bare.id).note == "X" * 4000


@pytest.mark.parametrize(
    "original, message",
    [
        ("", "Hi, invoice 0001 is due."),
        ("Thanks!", "Hi, invoice 0001 is due."),
        ("Earlier nudge\n\n———\nThanks!", "Hi, invoice 0001 is due."),
        ("O" * 3000, "M" * 1500),
    ],
)
def test_reminder_note_matches_the_sandbox_client_put(gw, original, message):
    invoice = {"id": "INV2-1", "status": "SENT",
               "detail": {"currency_code": "USD", "invoice_number": "0001", "note": original}}
    put_notes: list[str] = []

    def fake_paypal(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/oauth2/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 3600})
        if request.method == "PUT":
            put_notes.append(json.loads(request.content)["detail"]["note"])
        if request.url.path.endswith("/remind"):
            return httpx.Response(204)
        return httpx.Response(200, json=invoice)

    sandbox = SandboxPayPal("id", "secret", "https://api-m.sandbox.paypal.com",
                            transport=httpx.MockTransport(fake_paypal))
    sandbox.remind("INV2-1", "s", message)

    inv = gw.send(gw.create_draft(draft(note=original)).id)
    gw.remind(inv.id, "s", message)
    assert put_notes == [gw.get(inv.id).note]


def test_remind_without_text_or_on_a_draft_leaves_the_note_alone(gw):
    sent = gw.send(gw.create_draft(draft(note="Original")).id)
    gw.remind(sent.id, "s", "")
    assert gw.get(sent.id).note == "Original"
    d = gw.create_draft(draft(note="Original"))
    with pytest.raises(PayPalError):
        gw.remind(d.id, "s", "Pay up")
    assert gw.get(d.id).note == "Original"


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
    assert e.value.message == "payment $999.00 exceeds amount due $200.00"


def test_overpayment_error_groups_thousands(gw):
    big = draft(items=[InvoiceItem(name="Retainer", unit_amount="4270.00")])
    inv = gw.send(gw.create_draft(big).id)
    with pytest.raises(PayPalError) as e:
        gw.record_payment(inv.id, "5000.00")
    assert e.value.message == "payment $5,000.00 exceeds amount due $4,270.00"
    assert gw.get(inv.id).due_amount == "4270.00"  # the data form is unchanged


@pytest.mark.parametrize("amount", ["0", "-5", "0.004", "abc", "1_000"])
def test_non_positive_or_junk_payment_rejected(gw, amount):
    inv = gw.send(gw.create_draft(draft()).id)
    with pytest.raises(PayPalError) as e:
        gw.record_payment(inv.id, amount)  # "0.004" rounds to $0.00
    assert (e.value.name, e.value.status_code) == ("INVALID_AMOUNT", 422)
    assert gw.get(inv.id).due_amount == "200.00"


def test_partial_payment_that_rounds_to_zero_is_rejected(gw):
    small = draft(items=[InvoiceItem(name="x", unit_amount="0.40")])
    inv = gw.send(gw.create_draft(small).id)
    with pytest.raises(PayPalError) as e:
        gw.simulate_client_payment(inv.id, fraction=0.01)  # $0.004 -> $0.00
    assert e.value.name == "INVALID_AMOUNT"

    half = draft(items=[InvoiceItem(name="x", unit_amount="0.50")])
    inv = gw.send(gw.create_draft(half).id)
    part = gw.simulate_client_payment(inv.id, fraction=0.01)  # $0.005 -> $0.01
    assert (part.status, part.due_amount) == (STATUS_PARTIALLY_PAID, "0.49")


def test_payment_on_unknown_invoice_404(gw):
    with pytest.raises(PayPalError) as e:
        gw.record_payment("MOCK-NOPE", "1.00")
    assert (e.value.name, e.value.status_code) == ("RESOURCE_NOT_FOUND", 404)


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

    # PayPal cancels sent invoices only; a draft stays a draft and is deleted.
    d2 = gw.create_draft(draft())
    with pytest.raises(PayPalError) as e:
        gw.cancel(d2.id)
    assert e.value.name == "INVALID_INVOICE_STATUS"
    assert gw.get(d2.id).status == STATUS_DRAFT
    gw.delete_draft(d2.id)

    # ...and never a paid or partially paid one (CANNOT_CANCEL_PAID_INVOICE).
    part = gw.send(gw.create_draft(draft()).id)
    gw.simulate_client_payment(part.id, fraction=0.5)
    with pytest.raises(PayPalError):
        gw.cancel(part.id)
    assert gw.get(part.id).status == STATUS_PARTIALLY_PAID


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
