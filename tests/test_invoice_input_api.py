"""HTTP-level checks (demo mode) for invoice input and simulator fidelity.

A draft PayPal would refuse gets a 422 and is never created or sent; the
simulator's cancel and payment rules match PayPal's; and approving a reminder
writes its text into the invoice's note, as the sandbox client does.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings

LINE = {"name": "Logo design", "quantity": "1", "unit_amount": "800.00"}


@pytest.fixture()
def client(tmp_path):
    settings = load_settings(
        {"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")}
    )
    with TestClient(create_app(settings)) as c:
        yield c


def create(client, send: bool = True, **draft):
    body = {"client_name": "Acme Studios", "client_email": "billing@acmestudios.test",
            "items": [LINE], **draft}
    return client.post("/api/invoices", json={"draft": body, "send": send})


def invoice_count(client) -> int:
    return len(client.get("/api/invoices").json()["invoices"])


@pytest.mark.parametrize(
    "bad",
    [
        {"client_name": "", "client_email": ""},
        {"client_name": "   "},
        {"client_email": "not-an-email"},
        {"term_days": 10**9},  # used to overflow into a 500
        {"term_days": -1},
        {"term_days": 14, "due_date": "2099-01-01"},
        {"items": [{"name": "Freebie", "quantity": "1", "unit_amount": "0.00"}]},
        {"items": [{"name": "Hours", "quantity": "1_000", "unit_amount": "5.00"}]},
    ],
)
def test_bad_drafts_are_422_and_never_created(client, bad):
    before = invoice_count(client)
    assert create(client, **bad).status_code == 422
    assert invoice_count(client) == before


def test_net_zero_is_due_today(client):
    r = create(client, term_days=0)
    assert r.status_code == 201, r.text
    inv = r.json()
    assert inv["due_date"] == inv["issue_date"]


def test_created_invoice_stores_canonical_quantity_and_half_up_total(client):
    line = {"name": "Hours", "quantity": " 12.5 ", "unit_amount": "85.25"}
    inv = create(client, items=[line], client_name="  Acme Studios ").json()
    assert inv["items"][0]["quantity"] == "12.5"
    assert inv["total"] == "1065.63"  # 1065.625 rounds half up, like the preview
    assert inv["client_name"] == "Acme Studios"


def test_cancel_is_for_sent_invoices_and_drafts_are_deleted(client):
    draft = create(client, send=False).json()
    assert client.post(f"/api/invoices/{draft['id']}/cancel").status_code == 422
    assert client.delete(f"/api/invoices/{draft['id']}").status_code == 200

    sent = create(client).json()
    r = client.post(f"/api/invoices/{sent['id']}/cancel")
    assert r.status_code == 200
    assert r.json()["status"] == "CANCELLED"


@pytest.mark.parametrize("amount", ["0", "-5", "0.004"])
def test_record_payment_must_be_at_least_a_cent(client, amount):
    inv = create(client).json()
    r = client.post(f"/api/invoices/{inv['id']}/record-payment", json={"amount": amount})
    assert r.status_code == 422


def test_simulated_partial_payment_rounding(client):
    tiny = create(client, items=[{"name": "x", "quantity": "1", "unit_amount": "0.40"}]).json()
    r = client.post("/api/demo/simulate",
                    json={"invoice_id": tiny["id"], "action": "partial", "fraction": 0.01})
    assert r.status_code == 422  # 1% of $0.40 is $0.004 -> $0.00

    half = create(client, items=[{"name": "x", "quantity": "1", "unit_amount": "0.50"}]).json()
    r = client.post("/api/demo/simulate",
                    json={"invoice_id": half["id"], "action": "partial", "fraction": 0.01})
    assert r.status_code == 200
    assert r.json()["due_amount"] == "0.49"  # 1% of $0.50 is $0.005 -> $0.01


def test_approved_reminder_lands_in_the_invoice_note(client):
    original = {i["id"]: i["note"] for i in client.get("/api/invoices").json()["invoices"]}
    queue = client.get("/api/chase/queue").json()["queue"]
    item = next(i for i in queue if original[i["invoice"]["id"]])  # seed 1006 has a note
    rem = item["reminder"]
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 200

    after = {i["id"]: i["note"] for i in client.get("/api/invoices").json()["invoices"]}
    invoice_id = item["invoice"]["id"]
    assert after[invoice_id] == f"{rem['note']}\n\n———\n{original[invoice_id]}"
