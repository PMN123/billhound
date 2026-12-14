"""The activity log (events table + GET /api/activity), the chase API's policy
decisions and held-back list, and the invoice links ("Open in PayPal").

Demo mode, deterministic AI fallback. Seeds: MOCK-1006 gentle (10d, $800),
MOCK-1008 firm (25d, $1750), MOCK-1009 final (48d, $400); MOCK-1010 (Juniper,
$720) falls due on day 3, so it is gentle from day 4 (4 days late at +7).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app, invoice_links
from billhound.config import load_settings
from billhound.core.clock import Clock
from billhound.core.store import ACTORS, Store, default_actor

from .conftest import make_invoice


@pytest.fixture()
def client(tmp_path):
    settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")})
    with TestClient(create_app(settings)) as c:
        yield c


def _activity(client, **params) -> list[dict]:
    return client.get("/api/activity", params=params).json()["events"]


def _queue(client) -> dict:
    return {i["invoice"]["id"]: i for i in client.get("/api/chase/queue").json()["queue"]}


# ------------------------------------------------------------ events table --
def test_log_rows_carry_both_clocks_an_actor_and_the_invoice(tmp_path):
    clock = Clock(offset_days=7)
    store = Store(tmp_path / "bh.db", clock=clock)
    store.log_event("reminder.sent", {"invoice_id": "INV-1", "number": "0001", "via": "autopilot"})
    store.log_event("demo.client_paid", {"id": "INV-2"})
    store.log_event("demo.time_travel", {"days": 7}, actor="user", at=datetime(2026, 1, 2, tzinfo=timezone.utc))
    newest, paid, sent = store.activity()
    assert (sent["actor"], sent["invoice_id"], sent["kind"]) == ("autopilot", "INV-1", "reminder.sent")
    assert (paid["actor"], paid["invoice_id"]) == ("simulator", "INV-2")
    # ts is the app's clock (7 days ahead), recorded_at the wall clock.
    gap = datetime.fromisoformat(sent["ts"]) - datetime.fromisoformat(sent["recorded_at"])
    assert abs(gap - timedelta(days=7)) < timedelta(seconds=5)  # read a moment apart
    assert newest["ts"] == "2026-01-02T00:00:00.000000+00:00"
    assert sent["ts"].endswith("+00:00") and len(sent["ts"]) == len(newest["ts"])
    with pytest.raises(ValueError):
        store.log_event("x", {}, actor="robot")
    # The dashboard feed keeps its shape.
    assert set(store.recent_events(1)[0]) == {"ts", "kind", "payload"}


def test_default_actor():
    assert default_actor("webhook.received", {}) == "webhook"
    assert default_actor("demo.client_paid", {}) == "simulator"
    assert default_actor("demo.seeded", {}) == "simulator"
    assert default_actor("autopilot.run", {}) == "autopilot"
    assert default_actor("reminder.sent", {"via": "autopilot"}) == "autopilot"
    assert default_actor("reminder.sent", {"via": "approval"}) == "user"
    assert default_actor("demo.time_travel", {}) == "user"
    assert default_actor("mcp.call", {}) == "mcp"
    assert default_actor("reminder.sent", {"via": "mcp"}) == "mcp"
    assert set(ACTORS) == {"user", "autopilot", "webhook", "simulator", "mcp"}


def test_an_older_events_table_gains_the_new_columns(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:  # the first release's schema and rows
        conn.execute(
            "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, "
            "kind TEXT NOT NULL, payload TEXT NOT NULL DEFAULT '{}')"
        )
        rows = [
            ("2026-11-01T10:00:00+00:00", "reminder.sent", {"invoice_id": "MOCK-1", "via": "autopilot"}),
            ("2026-11-01T11:00:00+00:00", "webhook.received", {"id": "MOCK-2", "simulated": True}),
            ("2026-11-01T12:00:00+00:00", "invoice.created", {"id": "MOCK-3"}),
        ]
        conn.executemany("INSERT INTO events(ts,kind,payload) VALUES(?,?,?)",
                         [(ts, kind, json.dumps(p)) for ts, kind, p in rows])
    store = Store(db)
    created, hook, sent = store.activity()
    assert [(r["actor"], r["invoice_id"]) for r in (sent, hook, created)] == [
        ("autopilot", "MOCK-1"), ("webhook", "MOCK-2"), ("user", "MOCK-3")]
    assert sent["recorded_at"] == sent["ts"] == "2026-11-01T10:00:00+00:00"
    Store(db)  # a second open finds nothing left to migrate
    store.log_event("demo.reset", {"count": 10})
    assert store.activity(1)[0]["actor"] == "user"


# ------------------------------------------------------------ activity API --
def test_every_agent_action_is_logged_with_its_actor(client):
    q = _queue(client)  # drafts three reminders
    approve = client.post(f"/api/chase/{q['MOCK-1006']['reminder']['id']}/approve",
                          json={"subject": q["MOCK-1006"]["reminder"]["subject"], "note": "Edited by me: $800.00"})
    assert approve.status_code == 200
    client.post(f"/api/chase/{q['MOCK-1008']['reminder']['id']}/dismiss")
    client.post("/api/settings", json={"autopilot": True, "tone": "firm"})
    client.post("/api/settings", json={"autopilot": True})  # no change: no row
    run = client.post("/api/chase/run").json()
    assert (run["sent"], run["skipped_final"]) == (0, 1)
    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1008", "action": "pay"})
    client.post("/api/demo/advance", json={"days": 7})

    rows = _activity(client)
    kinds = [(r["kind"], r["actor"]) for r in reversed(rows)]  # oldest first
    assert kinds[0] == ("demo.seeded", "simulator")
    assert kinds.count(("reminder.drafted", "user")) == 3
    for expected in [
        ("reminder.sent", "user"), ("reminder.dismissed", "user"), ("settings.changed", "user"),
        ("autopilot.held_final", "autopilot"), ("autopilot.run", "autopilot"),
        ("demo.client_paid", "simulator"), ("webhook.received", "webhook"), ("demo.time_travel", "user"),
    ]:
        assert expected in kinds, expected
    assert kinds.count(("settings.changed", "user")) == 1
    by_kind = {r["kind"]: r for r in rows}  # the newest of each kind
    assert by_kind["reminder.sent"]["payload"]["edited"] is True
    assert by_kind["reminder.sent"]["payload"]["via"] == "approval"
    assert by_kind["reminder.dismissed"]["payload"]["snoozed_days"] == 4
    assert by_kind["settings.changed"]["payload"] == {"tone": "firm", "autopilot": True}
    assert by_kind["autopilot.held_final"]["invoice_number"] == "1009"
    assert by_kind["autopilot.run"]["payload"] == {"sent": 0, "skipped_final": 1, "skipped_stale": 0, "errors": 0}
    assert by_kind["webhook.received"]["payload"]["simulated"] is True
    # Every actor but an MCP client, which tests/test_mcp.py drives.
    assert {r["actor"] for r in rows} == set(ACTORS) - {"mcp"}


def test_activity_times_follow_the_virtual_clock(client):
    today = date.fromisoformat(client.get("/api/status").json()["today"])
    client.post("/api/demo/advance", json={"days": 7})
    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"})
    body = client.get("/api/activity").json()
    assert (body["mode"], body["clock_offset_days"]) == ("demo", 7)
    assert body["today"] == (today + timedelta(days=7)).isoformat()
    paid = next(r for r in body["events"] if r["kind"] == "demo.client_paid")
    seeded = next(r for r in body["events"] if r["kind"] == "demo.seeded")
    local = lambda iso: datetime.fromisoformat(iso).astimezone().date()  # noqa: E731
    assert local(paid["ts"]) == today + timedelta(days=7)  # the day the invoice says it was paid
    assert local(paid["recorded_at"]) == today
    assert local(seeded["ts"]) == today
    invoice = next(i for i in client.get("/api/invoices").json()["invoices"] if i["id"] == "MOCK-1006")
    assert datetime.fromisoformat(invoice["paid_at"]).date() == local(paid["ts"])


def test_activity_filters_limits_and_shape(client):
    client.get("/api/chase/queue")
    rows = _activity(client)
    assert {"id", "ts", "recorded_at", "kind", "actor", "invoice_id", "invoice_number", "payload"} <= set(rows[0])
    assert [r["id"] for r in rows] == sorted((r["id"] for r in rows), reverse=True)  # newest first
    drafted = next(r for r in rows if r["kind"] == "reminder.drafted")
    assert drafted["invoice_number"] in {"1006", "1008", "1009"}
    assert {r["actor"] for r in _activity(client, actor="simulator")} == {"simulator"}
    assert len(_activity(client, limit=2)) == 2
    assert client.get("/api/activity", params={"actor": "robot"}).status_code == 422
    assert client.get("/api/activity", params={"limit": 0}).status_code == 422
    store = client.app.state.billhound.store
    for _ in range(2010):
        store.log_event("test.tick", {})
    assert len(_activity(client, limit=5000)) == 2000  # capped


def test_demo_reset_clears_the_log_and_says_so(client):
    client.get("/api/chase/queue")
    client.post("/api/demo/reset")
    assert [(r["kind"], r["actor"]) for r in _activity(client)] == [("demo.reset", "user")]


def test_autopilot_logs_each_send_and_failure(client, monkeypatch):
    client.post("/api/demo/advance", json={"days": 5})  # 1006 -> 15 days: firm
    client.get("/api/chase/queue")
    client.post("/api/settings", json={"autopilot": True})
    gw = client.app.state.billhound.gateway
    from billhound.paypal.base import PayPalError

    def refuse(invoice_id, subject, note):
        if invoice_id == "MOCK-1008":
            raise PayPalError("API caller can send only 2 reminders in a day", name="RATE_LIMIT_REACHED",
                              status_code=429)

    monkeypatch.setattr(gw, "remind", refuse)
    assert client.post("/api/chase/run").json()["sent"] == 2  # 1006 firm, 1010 gentle (2 days)
    rows = [r for r in _activity(client, actor="autopilot")]
    assert [(r["kind"], r["invoice_number"]) for r in reversed(rows)] == [
        ("autopilot.held_final", "1009"), ("reminder.error", "1008"), ("reminder.sent", "1006"),
        ("reminder.sent", "1010"), ("autopilot.run", "")]
    assert rows[0]["payload"]["errors"] == 1


def test_an_approval_paypal_refuses_is_logged_and_stays_pending(client, monkeypatch):
    rem = _queue(client)["MOCK-1006"]["reminder"]
    from billhound.paypal.base import PayPalError

    def refuse(invoice_id, subject, note):
        raise PayPalError("API caller can send only 2 reminders in a day", name="RATE_LIMIT_REACHED", status_code=429)

    monkeypatch.setattr(client.app.state.billhound.gateway, "remind", refuse)
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 429
    error = next(r for r in _activity(client) if r["kind"] == "reminder.error")
    assert (error["actor"], error["payload"]["via"], error["invoice_number"]) == ("user", "approval", "1006")
    assert client.app.state.billhound.store.get_reminder(rem["id"]).status == "pending"


def test_stale_drafts_are_retired_with_the_reason(client):
    client.get("/api/chase/queue")
    client.post("/api/demo/advance", json={"days": 7})
    client.get("/api/chase/queue")
    retired = {r["invoice_number"]: r["payload"]["reason"] for r in _activity(client) if r["kind"] == "reminder.retired"}
    assert retired["1006"] == "the invoice is now at the firm stage"
    assert retired["1009"] == "the invoice is now 55 days overdue"


# ------------------------------------------------------------- decisions --
def test_chase_cards_carry_the_policy_decision(client):
    body = client.get("/api/chase/queue").json()
    assert body["policy"]["min_days_between"] == 4 and body["policy"]["max_reminders"] == 5
    q = {i["invoice"]["id"]: i for i in body["queue"]}
    gentle, final = q["MOCK-1006"]["decision"], q["MOCK-1009"]["decision"]
    today = date.fromisoformat(client.get("/api/status").json()["today"])
    assert (gentle["remind"], gentle["stage"], gentle["days_overdue"]) == (True, "gentle", 10)
    assert gentle["reason"] == q["MOCK-1006"]["reason"] == "10 days overdue — 1st nudge, gentle stage"
    assert gentle["next_after_send_on"] == (today + timedelta(days=4)).isoformat()
    assert (gentle["requires_approval"], gentle["autopilot_may_send"]) == (False, True)
    assert (final["requires_approval"], final["autopilot_may_send"]) == (True, False)
    assert body["held"] == []


def test_a_sent_reminder_moves_its_invoice_to_held_until_the_cap_clears(client):
    rem = _queue(client)["MOCK-1006"]["reminder"]
    today = date.fromisoformat(client.get("/api/status").json()["today"])
    r = client.post(f"/api/chase/{rem['id']}/approve", json={}).json()
    assert r["next_reminder_on"] == (today + timedelta(days=4)).isoformat()
    body = client.get("/api/chase/queue").json()
    assert "MOCK-1006" not in {i["invoice"]["id"] for i in body["queue"]}
    (held,) = body["held"]
    assert held["invoice"]["id"] == "MOCK-1006"
    d = held["decision"]
    assert (d["remind"], d["stop"], d["reminders_sent"]) == (False, "frequency_cap", 1)
    assert d["reason"] == held["reason"] == "reminded today — next nudge allowed in 4 days"
    assert d["next_eligible_on"] == r["next_reminder_on"]
    # Skipped drafts are held too, until their quiet window ends.
    skipped = _queue(client)["MOCK-1008"]["reminder"]
    client.post(f"/api/chase/{skipped['id']}/dismiss")
    held = {i["invoice"]["id"]: i["decision"] for i in client.get("/api/chase/queue").json()["held"]}
    assert held["MOCK-1008"]["stop"] == "snooze"
    assert held["MOCK-1008"]["snoozed_until"] == (today + timedelta(days=4)).isoformat()
    client.post("/api/demo/advance", json={"days": 4})
    body = client.get("/api/chase/queue").json()
    assert {"MOCK-1006", "MOCK-1008"} <= {i["invoice"]["id"] for i in body["queue"]}
    assert body["held"] == []


# ------------------------------------------------------------------ links --
def test_simulator_invoices_have_no_paypal_page(client):
    for inv in client.get("/api/invoices").json()["invoices"]:
        assert inv["links"] == {"simulated": True, "paypal": None, "client": None}
    item = next(iter(_queue(client).values()))
    assert item["invoice"]["links"]["simulated"] is True


def test_sandbox_links_are_https_sandbox_pages_only():
    inv = make_invoice().model_copy(update={
        "merchant_link": "https://www.sandbox.paypal.com/invoice/details/INV2-ABCD",
        "pay_link": "https://www.sandbox.paypal.com/invoice/p/#ABCD",
    })
    assert invoice_links(inv, simulated=False) == {
        "simulated": False,
        "paypal": "https://www.sandbox.paypal.com/invoice/details/INV2-ABCD",
        "client": "https://www.sandbox.paypal.com/invoice/p/#ABCD",
    }
    for bad in ("javascript:alert(1)", "http://www.sandbox.paypal.com/invoice/details/X",
                "https://www.paypal.com/invoice/details/X", "https://sandbox.paypal.com.evil.test/x",
                "https://evil.test/?u=sandbox.paypal.com", "https://demo.billhound.invalid/pay/MOCK-1006", ""):
        assert invoice_links(inv.model_copy(update={"merchant_link": bad, "pay_link": bad}),
                             simulated=False)["paypal"] is None, bad
    assert invoice_links(inv, simulated=True) == {"simulated": True, "paypal": None, "client": None}


def test_a_sparse_list_entry_keeps_links_a_fuller_read_gave(client):
    state = client.app.state.billhound
    full = state.gateway.get("MOCK-1006").model_copy(update={
        "merchant_link": "https://www.sandbox.paypal.com/invoice/details/INV2-1006"})
    state.store.upsert_invoices([full])
    listed = state.refresh_invoices()  # the simulator's list carries no invoicer link
    assert next(i for i in listed if i.id == "MOCK-1006").merchant_link == full.merchant_link
    assert state.store.get_invoice("MOCK-1006").merchant_link == full.merchant_link
