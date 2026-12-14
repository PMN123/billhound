"""Input models: money rounding, canonical quantities and draft checks.

These rules make demo and sandbox mode treat the same input the same way:
what the review card previews is what gets billed, and a draft PayPal would
refuse is refused up front with a 422 instead of being created and sent.
"""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from billhound.core.models import InvoiceDraftInput, InvoiceItem, fmt_money, items_total, money, money_text
from billhound.paypal.client import SandboxPayPal

#: PayPal Invoicing v2 ``item.quantity``: a string of at most 14 characters
#: matching ``^\d+(.\d{1,5})?$`` (dot escaped here, so "1e3" can't sneak by).
PAYPAL_QUANTITY = re.compile(r"\d+(\.\d{1,5})?")


def item(quantity: str = "1", unit_amount: str = "10.00", name: str = "Work") -> InvoiceItem:
    return InvoiceItem(name=name, quantity=quantity, unit_amount=unit_amount)


def draft(**kw) -> InvoiceDraftInput:
    base = dict(client_name="Acme Co", client_email="billing@acme.test", items=[item()])
    base.update(kw)
    return InvoiceDraftInput(**base)


# ------------------------------------------------------------------ money --
@pytest.mark.parametrize(
    "raw, cents",
    [
        ("1.005", "1.01"),
        ("0.825", "0.83"),
        ("12.345", "12.35"),
        ("2.675", "2.68"),
        ("1.025", "1.03"),
        ("0.005", "0.01"),
        ("0.004", "0.00"),
        ("-1.005", "-1.01"),
        ("800", "800.00"),
        (" 19.99 ", "19.99"),
    ],
)
def test_money_rounds_half_up(raw, cents):
    assert money(raw) == Decimal(cents)
    assert fmt_money(raw) == cents


def test_money_rounds_a_float_by_its_shortest_repr():
    assert fmt_money(1.005) == "1.01"  # str(1.005) is "1.005", not 1.00499...


@pytest.mark.parametrize("junk", ["1_000", "１２", "1,000", "inf", "nan", "", "ten"])
def test_money_rejects_what_the_preview_reads_as_zero_or_junk(junk):
    with pytest.raises(ValueError):
        money(junk)


@pytest.mark.parametrize(
    "value, currency, text",
    [
        ("4270.00", "USD", "$4,270.00"),  # the dashboard's "$4,270.00"
        ("1750", "USD", "$1,750.00"),
        ("999.99", "USD", "$999.99"),
        ("1234567.891", "USD", "$1,234,567.89"),
        (Decimal("1.005"), "USD", "$1.01"),  # money()'s half-up cents
        ("0", "USD", "$0.00"),
        ("-1250.50", "USD", "-$1,250.50"),
        ("1980.00", "EUR", "1,980.00 EUR"),  # no dollar sign on another currency
        ("980.00", "eur", "980.00 EUR"),
    ],
)
def test_money_text_groups_thousands_as_the_dashboard_does(value, currency, text):
    assert money_text(value, currency) == text


def test_money_text_is_for_people_and_fmt_money_stays_the_data_form():
    assert money_text("4270.00") == "$4,270.00"  # dollars unless told otherwise
    assert fmt_money("4270.00") == "4270.00"  # what PayPal and the JSON API carry
    with pytest.raises(ValueError):
        money_text("ten")


def test_unit_amount_rounds_half_up():
    assert item(unit_amount="0.825").unit_amount == "0.83"


# --------------------------------------------------------------- quantity --
@pytest.mark.parametrize(
    "raw, canonical",
    [
        (" 2 ", "2"),
        ("2 ", "2"),
        ("+3", "3"),
        (".5", "0.5"),
        ("1E+3", "1000"),
        ("1e3", "1000"),
        ("2.50", "2.5"),
        ("3.", "3"),
        ("0003", "3"),
        ("12", "12"),
        ("10", "10"),
        ("12.5", "12.5"),
        ("0.123456", "0.12346"),
        ("1.33333333", "1.33333"),
        ("0.000005", "0.00001"),
        ("1000000", "1000000"),
    ],
)
def test_quantity_is_stored_in_the_form_paypal_accepts(raw, canonical):
    quantity = item(quantity=raw).quantity
    assert quantity == canonical
    assert PAYPAL_QUANTITY.fullmatch(quantity) and len(quantity) <= 14


@pytest.mark.parametrize(
    "bad",
    ["1_000", "１２", "0.000004", "1e-7", "-3", "-0", "0", "", "  ", "abc", "2 hrs",
     "inf", "nan", "1000000.5", "1E+30"],
)
def test_quantity_rejects_junk_and_values_paypal_cannot_hold(bad):
    with pytest.raises(ValidationError):
        item(quantity=bad)


def test_sandbox_client_sends_the_canonical_quantity():
    created: list[dict] = []

    def fake_paypal(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/oauth2/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 3600})
        body = json.loads(request.content or b"{}")
        created.append(body)
        return httpx.Response(201, json={"id": "INV2-QTY", "status": "DRAFT", **body})

    client = SandboxPayPal(
        "id", "secret", "https://api-m.sandbox.paypal.com",
        transport=httpx.MockTransport(fake_paypal),
    )
    client.create_draft(draft(number="0001", items=[item(quantity=" .5 ")]))
    assert created[-1]["items"][0]["quantity"] == "0.5"


# ------------------------------------------------------------------ draft --
def test_draft_strips_the_client_fields():
    d = draft(client_name="  Acme Co  ", client_email="  billing@acme.test\n")
    assert (d.client_name, d.client_email) == ("Acme Co", "billing@acme.test")


@pytest.mark.parametrize("name", ["", "   ", "\t\n", "x" * 301])
def test_draft_rejects_a_blank_or_oversized_client_name(name):
    with pytest.raises(ValidationError, match="client name"):
        draft(client_name=name)


@pytest.mark.parametrize(
    "email",
    [
        "",
        "   ",
        "not-an-email",
        "a@b",
        "a@b.c",
        "@acme.test",
        "billing@",
        "bill ing@acme.test",
        "billing@@acme.test",
        "bil..ling@acme.test",
        ".billing@acme.test",
        "billing.@acme.test",
        "billing@acme..test",
        "x" * 65 + "@acme.test",
        "a@" + "b" * 250 + ".test",
    ],
)
def test_draft_rejects_a_malformed_client_email(email):
    with pytest.raises(ValidationError, match="client_email"):
        draft(client_email=email)


@pytest.mark.parametrize(
    "email", ["billing@acme.test", "o'brien+invoices@mail.acme.co.uk", "A.B-C_d%e@Sub-1.Example.COM"]
)
def test_draft_accepts_addresses_paypal_accepts(email):
    assert draft(client_email=email).client_email == email


@pytest.mark.parametrize("days", [-1, 366, 10**9])
def test_draft_rejects_out_of_range_terms(days):
    with pytest.raises(ValidationError, match="term_days"):
        draft(term_days=days)


def test_draft_accepts_net_zero_up_to_a_year():
    assert draft(term_days=0).term_days == 0
    assert draft(term_days=365).term_days == 365


def test_draft_takes_a_due_date_or_term_days_not_both():
    with pytest.raises(ValidationError, match="not both"):
        draft(due_date=date(2030, 1, 1), term_days=14)
    assert draft(due_date=date(2030, 1, 1)).term_days is None


@pytest.mark.parametrize(
    "items",
    [
        [item(unit_amount="0.00")],
        [item(unit_amount="0.00"), item(quantity="3", unit_amount="0")],
        [item(quantity="0.001", unit_amount="1.00")],  # $0.001 rounds to $0.00
    ],
)
def test_draft_rejects_a_zero_total(items):
    with pytest.raises(ValidationError, match="total"):
        draft(items=items)


def test_a_free_line_next_to_a_paid_one_is_fine():
    d = draft(items=[item(unit_amount="0.00", name="Free consult"), item("2.5", "0.33")])
    assert items_total(d.items) == Decimal("0.83")
