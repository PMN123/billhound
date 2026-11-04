"""End-to-end API tests in demo mode with the deterministic AI fallback.

This is the same path a judge takes on first run: zero keys, seeded book,
extract -> create -> chase -> approve -> paid.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings


@pytest.fixture()
def client(tmp_path):
    settings = load_settings(
        {"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")}
    )
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def test_status_reports_demo_and_fallback(client):
    s = client.get("/api/status").json()
    assert s["mode"] == "demo"
    assert s["ai_provider"] == "deterministic"
    assert s["autopilot"] is False


def test_seeded_invoices_listed(client):
    data = client.get("/api/invoices").json()
    assert len(data["invoices"]) == 10
    overdue = [i for i in data["invoices"] if i["days_overdue"] > 0]
    assert len(overdue) == 3


def test_stats_and_clients(client):
    stats = client.get("/api/stats").json()
    assert float(stats["outstanding"]) > 0
    assert stats["overdue_count"] == 3

    clients = client.get("/api/clients").json()["clients"]
    assert len(clients) == 4
    grades = {c["name"]: c["grade"] for c in clients}
    # The problem child must grade worse than the dream client.
    assert grades["Nimbus Labs"] in ("D", "F")
    assert grades["Maple & Co"] == "A"
    # Riskiest first
    assert clients[0]["name"] == "Nimbus Labs"


def test_extract_create_send_flow(client):
    r = client.post(
        "/api/invoices/extract",
        json={"text": "Invoice Acme Studios $800 for logo design, net 14, billing@acmestudios.test"},
    )
    assert r.status_code == 200
    x = r.json()
    assert x["source"] in ("ai", "fallback")
    assert x["items"], "extraction must produce at least one line item"

    create = client.post(
        "/api/invoices",
        json={
            "draft": {
                "client_name": x["client_name"] or "Acme Studios",
                "client_email": x["client_email"] or "billing@acmestudios.test",
                "currency": "USD",
                "items": x["items"],
                "term_days": x["due_days"] or 14,
                "note": "",
            },
            "send": True,
        },
    )
    assert create.status_code == 201, create.text
    inv = create.json()
    assert inv["status"] == "SENT"
    assert inv["pay_link"]

    listed = client.get("/api/invoices").json()["invoices"]
    assert any(i["id"] == inv["id"] for i in listed)


def test_invalid_draft_rejected(client):
    r = client.post(
        "/api/invoices",
        json={"draft": {"client_name": "X", "client_email": "x@y.test", "items": []}, "send": False},
    )
    assert r.status_code == 422


def test_chase_queue_drafts_and_approval_sends(client):
    q = client.get("/api/chase/queue").json()
    assert len(q["queue"]) == 3  # the three overdue seeds
    item = q["queue"][0]
    rem = item["reminder"]
    assert rem["status"] == "pending"
    assert rem["subject"] and rem["note"]
    assert item["invoice"]["number"] in rem["subject"] or item["invoice"]["number"] in rem["note"]

    # Approve with a human edit
    r = client.post(
        f"/api/chase/{rem['id']}/approve",
        json={"subject": rem["subject"], "note": rem["note"] + "\nP.S. Thanks!"},
    )
    assert r.status_code == 200

    # The queue should not re-draft the same stage immediately (frequency cap)
    q2 = client.get("/api/chase/queue").json()
    ids = [i["reminder"]["id"] for i in q2["queue"]]
    assert rem["id"] not in ids
    assert len(q2["queue"]) <= 2

    # reminders_sent shows up on the invoice list
    listed = client.get("/api/invoices").json()["invoices"]
    chased = next(i for i in listed if i["id"] == item["invoice"]["id"])
    assert chased["reminders_sent"] == 1


def test_approve_twice_conflicts(client):
    q = client.get("/api/chase/queue").json()
    rem = q["queue"][0]["reminder"]
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 200
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 409


def test_dismiss_snoozes_invoice_for_cooldown(client):
    q = client.get("/api/chase/queue").json()
    rem = q["queue"][-1]["reminder"]
    inv_id = rem["invoice_id"]
    r = client.post(f"/api/chase/{rem['id']}/dismiss")
    assert r.status_code == 200
    assert r.json()["snoozed_days"] >= 1

    # Snoozed: the invoice disappears from the queue instead of re-drafting.
    q2 = client.get("/api/chase/queue").json()
    assert all(i["invoice"]["id"] != inv_id for i in q2["queue"])

    # ...and comes back once the quiet window has passed (demo time travel).
    client.post("/api/demo/advance", json={"days": 5})
    q3 = client.get("/api/chase/queue").json()
    assert any(i["invoice"]["id"] == inv_id for i in q3["queue"])


def test_redraft_replaces_without_snoozing(client):
    q = client.get("/api/chase/queue").json()
    rem = q["queue"][0]["reminder"]
    assert client.post(f"/api/chase/{rem['id']}/redraft").status_code == 200
    q2 = client.get("/api/chase/queue").json()
    fresh = next(i["reminder"] for i in q2["queue"] if i["invoice"]["id"] == rem["invoice_id"])
    assert fresh["id"] != rem["id"]  # a brand-new draft, immediately
    assert fresh["status"] == "pending"


def test_reminder_cooldown_respects_demo_clock(client):
    # Travel first, then send: the cooldown must be measured in DEMO time.
    client.post("/api/demo/advance", json={"days": 7})
    q = client.get("/api/chase/queue").json()
    rem = q["queue"][0]["reminder"]
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 200
    q2 = client.get("/api/chase/queue").json()
    # Just reminded (in demo time) -> the frequency cap keeps it out.
    assert all(i["invoice"]["id"] != rem["invoice_id"] for i in q2["queue"])


def test_chase_count_is_pure(client):
    c1 = client.get("/api/chase/count").json()["count"]
    c2 = client.get("/api/chase/count").json()["count"]
    assert c1 == c2 == 3
    # Counting never drafted anything: the first queue call creates the drafts.
    q = client.get("/api/chase/queue").json()
    assert len(q["queue"]) == c1


def test_record_payment_bad_amount_is_422(client):
    q = client.get("/api/chase/queue").json()
    inv = q["queue"][0]["invoice"]
    r = client.post(f"/api/invoices/{inv['id']}/record-payment", json={"amount": "12,50"})
    assert r.status_code == 422
    assert r.json()["error"] == "INVALID_AMOUNT"


def test_demo_reset_clears_brief_cache(client):
    first = client.get("/api/brief").json()
    client.post("/api/demo/reset")
    second = client.get("/api/brief").json()
    assert second["generated_at"] != first["generated_at"]


def test_record_payment_settles_and_prunes(client):
    q = client.get("/api/chase/queue").json()
    inv = q["queue"][0]["invoice"]
    r = client.post(f"/api/invoices/{inv['id']}/record-payment", json={})
    assert r.status_code == 200
    assert r.json()["status"] == "MARKED_AS_PAID"
    q2 = client.get("/api/chase/queue").json()
    assert all(i["invoice"]["id"] != inv["id"] for i in q2["queue"])


def test_demo_simulate_and_time_travel(client):
    listed = client.get("/api/invoices").json()["invoices"]
    current = next(i for i in listed if i["status"] == "SENT" and i["days_overdue"] == 0)
    paid = client.post(
        "/api/demo/simulate", json={"invoice_id": current["id"], "action": "pay"}
    ).json()
    assert paid["status"] == "PAID"

    before = client.get("/api/status").json()["today"]
    adv = client.post("/api/demo/advance", json={"days": 7}).json()
    assert adv["offset_days"] == 7
    assert adv["today"] > before

    # Aging must respond to time travel
    listed2 = client.get("/api/invoices").json()["invoices"]
    m = {i["id"]: i for i in listed2}
    for inv in listed:
        if inv["days_overdue"] > 0 and inv["id"] in m and m[inv["id"]]["days_overdue"]:
            assert m[inv["id"]]["days_overdue"] == inv["days_overdue"] + 7


def test_time_travel_redrafts_escalated_reminders(client):
    # Draft the queue at today's stages...
    q1 = client.get("/api/chase/queue").json()
    stages1 = {i["invoice"]["id"]: i["reminder"]["stage"] for i in q1["queue"]}
    # ...travel far enough that the 25d invoice (firm) crosses into final (31+).
    client.post("/api/demo/advance", json={"days": 7})
    q2 = client.get("/api/chase/queue").json()
    for item in q2["queue"]:
        # The reminder draft must always match the invoice's CURRENT stage.
        assert item["reminder"]["stage"] == item["stage"]
    seed_1008 = next(i for i in q2["queue"] if i["invoice"]["number"] == "1008")
    assert stages1["MOCK-1008"] == "firm"
    assert seed_1008["stage"] == "final"


def test_autopilot_run_respects_final_notice_guardrail(client):
    client.post("/api/settings", json={"autopilot": True})
    client.get("/api/chase/queue")  # draft pending reminders
    r = client.post("/api/chase/run")
    assert r.status_code == 200
    body = r.json()
    # Seeds: 10d (gentle), 25d (firm), 48d (final) overdue.
    assert body["sent"] == 2
    assert body["skipped_final"] == 1  # final notices are NEVER auto-sent
    client.post("/api/settings", json={"autopilot": False})
    assert client.post("/api/chase/run").status_code == 409


def test_brief_has_real_numbers_only(client):
    b = client.get("/api/brief").json()
    assert b["headline"]
    assert b["brief_markdown"]
    assert isinstance(b["actions"], list)
    # cached on second call
    b2 = client.get("/api/brief").json()
    assert b2["generated_at"] == b["generated_at"]


def test_command_routes(client):
    r = client.post("/api/command", json={"text": "chase overdue invoices"}).json()
    assert r["intent"] == "chase_overdue"
    r2 = client.post(
        "/api/command",
        json={"text": "Invoice Juniper Design $450 for icon set, net 7, hello@juniperdesign.test"},
    ).json()
    assert r2["intent"] == "create_invoice"
    assert r2["extract"]["items"]


def test_settings_validation(client):
    assert client.post("/api/settings", json={"tone": "aggressive"}).status_code == 422
    ok = client.post("/api/settings", json={"tone": "firm"}).json()
    assert ok["tone"] == "firm"


def test_demo_endpoints_forbidden_in_sandbox(tmp_path):
    settings = load_settings(
        {
            "BILLHOUND_MODE": "sandbox",
            "PAYPAL_CLIENT_ID": "fake-id",
            "PAYPAL_CLIENT_SECRET": "fake-secret",
            "BILLHOUND_DB": str(tmp_path / "sb.db"),
        }
    )
    app = create_app(settings)
    with TestClient(app) as c:
        assert c.post("/api/demo/advance", json={"days": 1}).status_code == 403
        assert c.post("/api/demo/reset").status_code == 403
