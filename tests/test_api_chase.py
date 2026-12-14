"""Chase-queue integrity: a reminder only goes out while the policy still
wants it for the invoice as it is NOW, at most once, and never twice by race.

Demo mode, deterministic AI fallback. Seeds: MOCK-1006 gentle (10d, $800),
MOCK-1008 firm (25d, $1750), MOCK-1009 final (48d, $400); MOCK-1010 (Juniper,
$720) falls due on day 3, so it is gentle from day 4 (4 days late at +7).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from billhound.ai import skills
from billhound.api import create_app
from billhound.config import load_settings
from billhound.core import dunning


@pytest.fixture()
def client(tmp_path):
    settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")})
    with TestClient(create_app(settings)) as c:
        yield c


def _state(client):
    return client.app.state.billhound


def _queue(client) -> dict:
    """invoice id -> queue item."""
    return {i["invoice"]["id"]: i for i in client.get("/api/chase/queue").json()["queue"]}


def _text(reminder: dict) -> str:
    return reminder["subject"] + "\n" + reminder["note"]


def _reminders_sent(client, invoice_id: str) -> int:
    listed = client.get("/api/invoices").json()["invoices"]
    return next(i for i in listed if i["id"] == invoice_id)["reminders_sent"]


def _pending_by_invoice(client) -> dict:
    out: dict = {}
    for rem in _state(client).store.reminders_by_status("pending"):
        out.setdefault(rem.invoice_id, []).append(rem.id)
    return out


def _duplicate(client, reminder: dict) -> int:
    """Insert a second pending row for the same invoice, exactly as an
    overlapping queue load produced before drafting was serialized."""
    state = _state(client)
    rem = state.store.get_reminder(reminder["id"]).model_copy(
        update={"id": None, "created_at": state.clock.now(), "sent_at": None}
    )
    return state.store.add_reminder(rem).id


@pytest.fixture()
def delivered(client, monkeypatch):
    """Every gateway.remind call, in order (what PayPal would have sent)."""
    gw = _state(client).gateway
    calls: list[str] = []
    real = gw.remind

    def spy(invoice_id, subject, note):
        calls.append(invoice_id)
        return real(invoice_id, subject, note)

    monkeypatch.setattr(gw, "remind", spy)
    return calls


# ------------------------------------------------------------- payments --
def test_partial_payment_redrafts_with_the_new_balance(client):
    old = _queue(client)["MOCK-1009"]["reminder"]
    assert "$400.00" in old["subject"]

    r = client.post("/api/invoices/MOCK-1009/record-payment", json={"amount": "300.00"})
    assert r.status_code == 200
    assert r.json()["status"] == "PARTIALLY_PAID" and r.json()["due_amount"] == "100.00"

    fresh = _queue(client)["MOCK-1009"]["reminder"]
    assert fresh["id"] != old["id"]
    assert "$100.00" in _text(fresh) and "400.00" not in _text(fresh)
    # The pre-payment copy can no longer go out.
    assert client.post(f"/api/chase/{old['id']}/approve", json={}).status_code == 404


def test_simulated_partial_payment_never_sends_the_old_balance(client, delivered):
    old = _queue(client)["MOCK-1006"]["reminder"]
    paid = client.post(
        "/api/demo/simulate",
        json={"invoice_id": "MOCK-1006", "action": "partial", "fraction": 0.5},
    ).json()
    assert paid["status"] == "PARTIALLY_PAID" and paid["due_amount"] == "400.00"

    client.post("/api/settings", json={"autopilot": True})
    run = client.post("/api/chase/run").json()  # no queue reload in between
    assert run["sent"] == 1 and delivered == ["MOCK-1008"]
    assert _state(client).store.get_reminder(old["id"]) is None

    fresh = _queue(client)["MOCK-1006"]["reminder"]
    assert "$400.00" in _text(fresh) and "800.00" not in _text(fresh)


def test_payment_made_outside_the_app_makes_the_draft_stale(client, delivered):
    """In sandbox mode a client can pay part of an invoice through PayPal
    itself; the app only sees the new balance on its next listing."""
    old = _queue(client)["MOCK-1008"]["reminder"]
    _state(client).gateway.record_payment("MOCK-1008", "875.00")  # bypasses the API

    r = client.post(
        f"/api/chase/{old['id']}/approve", json={"subject": old["subject"], "note": old["note"]}
    )
    assert r.status_code == 409
    assert "875.00" in r.json()["message"] and "reload the chase queue" in r.json()["message"]
    assert delivered == []
    assert _state(client).store.get_reminder(old["id"]).status == "superseded"

    fresh = _queue(client)["MOCK-1008"]["reminder"]
    assert "$875.00" in _text(fresh) and "1750.00" not in _text(fresh).replace(",", "")


def test_a_stale_draft_names_the_new_balance_as_people_read_it(client, delivered):
    old = _queue(client)["MOCK-1008"]["reminder"]
    assert "$1,750.00" in _text(old)  # the template groups thousands like the dashboard
    _state(client).gateway.record_payment("MOCK-1008", "500.00")  # bypasses the API: 1250.00 left

    r = client.post(f"/api/chase/{old['id']}/approve", json={})
    assert r.status_code == 409
    assert "(the amount due is now $1,250.00)" in r.json()["message"]
    assert delivered == []

    # The redraft quotes the new balance grouped, and the stale check reads it as current.
    fresh = _queue(client)["MOCK-1008"]["reminder"]
    assert "$1,250.00" in _text(fresh) and "1750.00" not in _text(fresh).replace(",", "")
    assert client.post(f"/api/chase/{fresh['id']}/approve", json={}).status_code == 200
    assert delivered == ["MOCK-1008"]


def test_approve_rechecks_the_policy_before_sending(client, delivered):
    old = _queue(client)["MOCK-1009"]["reminder"]
    _state(client).gateway.record_payment("MOCK-1009", "400.00")  # settled outside the app
    r = client.post(f"/api/chase/{old['id']}/approve", json={})
    assert r.status_code == 409
    assert "MARKED_AS_PAID" in r.json()["message"]
    assert delivered == []


# ------------------------------------------------------------ day counts --
def test_day_count_redrafts_once_per_day(client, monkeypatch):
    calls: list[str] = []
    real = skills.draft_reminder

    def counting(*args, **kwargs):
        calls.append(kwargs["invoice"].id)
        return real(*args, **kwargs)

    monkeypatch.setattr(skills, "draft_reminder", counting)
    first = _queue(client)
    assert len(calls) == 3
    assert "48 days past due" in first["MOCK-1009"]["reminder"]["note"]

    # Same day: the drafts are reused, no new model call.
    again = _queue(client)
    assert {k: v["reminder"]["id"] for k, v in again.items()} == {
        k: v["reminder"]["id"] for k, v in first.items()
    }
    assert len(calls) == 3

    # A week later the card says 55 days, and so must the notice.
    client.post("/api/demo/advance", json={"days": 7})
    later = _queue(client)["MOCK-1009"]
    assert later["stage"] == "final" and later["invoice"]["days_overdue"] == 55
    assert later["reminder"]["id"] != first["MOCK-1009"]["reminder"]["id"]
    assert "55 days past due" in later["reminder"]["note"]
    assert "48 days" not in _text(later["reminder"])
    # One redraft per invoice for the new day, plus Juniper's first draft (due on day 3).
    assert sorted(calls[3:]) == ["MOCK-1006", "MOCK-1008", "MOCK-1009", "MOCK-1010"]


def test_autopilot_judges_the_final_guardrail_on_todays_stage(client, delivered):
    client.post("/api/settings", json={"autopilot": True})
    drafted = _queue(client)
    assert drafted["MOCK-1008"]["reminder"]["stage"] == "firm"  # 25 days

    client.post("/api/demo/advance", json={"days": 7})  # 1008 -> 32 days: final
    run = client.post("/api/chase/run").json()  # the queue was NOT reloaded
    assert run["sent"] == 0 and run["skipped_stale"] == 3
    assert delivered == []  # no firm copy for a final-stage invoice, no stale day counts

    reloaded = _queue(client)
    assert reloaded["MOCK-1008"]["reminder"]["stage"] == "final"
    run2 = client.post("/api/chase/run").json()
    assert run2["sent"] == 2 and run2["skipped_final"] == 2
    # Acme firm now (17 days) and Juniper gentle (4 days); both finals wait for a human.
    assert delivered == ["MOCK-1006", "MOCK-1010"]


# ------------------------------------------------- duplicates and caps --
def test_concurrent_queue_loads_draft_each_invoice_once(client, monkeypatch):
    calls: list[str] = []
    real = skills.draft_reminder

    def slow(*args, **kwargs):  # an AI provider takes seconds per draft
        calls.append(kwargs["invoice"].id)
        time.sleep(0.05)
        return real(*args, **kwargs)

    monkeypatch.setattr(skills, "draft_reminder", slow)
    with ThreadPoolExecutor(6) as pool:
        responses = list(pool.map(lambda _: client.get("/api/chase/queue"), range(6)))
    assert all(r.status_code == 200 for r in responses)

    pending = _pending_by_invoice(client)
    assert sorted(pending) == ["MOCK-1006", "MOCK-1008", "MOCK-1009"]
    assert all(len(ids) == 1 for ids in pending.values())
    assert sorted(calls) == ["MOCK-1006", "MOCK-1008", "MOCK-1009"]
    shown = {tuple(sorted(i["reminder"]["id"] for i in r.json()["queue"])) for r in responses}
    assert len(shown) == 1  # every load shows the same drafts


def test_queue_retires_duplicate_pending_drafts(client):
    item = _queue(client)["MOCK-1006"]
    extra = _duplicate(client, item["reminder"])
    assert len(_pending_by_invoice(client)["MOCK-1006"]) == 2

    shown = _queue(client)["MOCK-1006"]["reminder"]
    assert _pending_by_invoice(client)["MOCK-1006"] == [shown["id"]]
    retired = {item["reminder"]["id"], extra} - {shown["id"]}
    assert [_state(client).store.get_reminder(i).status for i in retired] == ["superseded"]


def test_autopilot_sends_one_reminder_per_invoice(client, delivered):
    item = _queue(client)["MOCK-1006"]
    _duplicate(client, item["reminder"])
    _duplicate(client, item["reminder"])

    client.post("/api/settings", json={"autopilot": True})
    run = client.post("/api/chase/run").json()
    assert run["sent"] == 2 and run["skipped_final"] == 1
    assert sorted(delivered) == ["MOCK-1006", "MOCK-1008"]
    assert _reminders_sent(client, "MOCK-1006") == 1
    assert "MOCK-1006" not in _pending_by_invoice(client)


def test_duplicates_never_beat_the_frequency_or_max_caps(client, delivered):
    """Each cycle: load the queue, plant duplicate drafts, run autopilot, wait
    out the cooldown. The caps must hold exactly."""
    client.post("/api/settings", json={"autopilot": True})
    ticks: list[list[str]] = []
    for _ in range(8):
        for item in _queue(client).values():
            _duplicate(client, item["reminder"])
            _duplicate(client, item["reminder"])
        before = len(delivered)
        client.post("/api/chase/run")
        ticks.append(delivered[before:])
        client.post("/api/demo/advance", json={"days": dunning.MIN_DAYS_BETWEEN_REMINDERS})

    # 1006 starts gentle at 10 days: sent on days 10, 14, 18, 22, 26 — then
    # the max-5 cap holds it before it would reach the final stage.
    assert delivered.count("MOCK-1006") == dunning.MAX_REMINDERS
    assert _reminders_sent(client, "MOCK-1006") == dunning.MAX_REMINDERS
    # 1008 (25 days) gets two firm nudges, then turns final: human approval only.
    assert delivered.count("MOCK-1008") == 2
    assert "MOCK-1009" not in delivered
    # 1010 falls due on day 3: nudged on days 4, 8, 12, 16 and 20, then capped.
    assert delivered.count("MOCK-1010") == dunning.MAX_REMINDERS
    assert all(len(tick) == len(set(tick)) for tick in ticks)  # one per invoice per tick


# ---------------------------------------------------- one draft, one send --
def test_dismiss_and_redraft_need_a_pending_draft(client):
    rem = _queue(client)["MOCK-1006"]["reminder"]
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 200
    sent = _state(client).store.get_reminder(rem["id"])

    dismiss = client.post(f"/api/chase/{rem['id']}/dismiss")
    assert dismiss.status_code == 409
    assert dismiss.json()["message"] == "reminder is already sent"
    assert client.post(f"/api/chase/{rem['id']}/redraft").status_code == 409

    after = _state(client).store.get_reminder(rem["id"])
    assert (after.status, after.sent_at) == ("sent", sent.sent_at)  # still counted
    assert _reminders_sent(client, "MOCK-1006") == 1

    for action in ("approve", "dismiss", "redraft"):
        assert client.post(f"/api/chase/987654/{action}", json={}).status_code == 404


def test_concurrent_approves_send_once(client, monkeypatch):
    rem = _queue(client)["MOCK-1009"]["reminder"]
    gw = _state(client).gateway
    calls: list[str] = []
    real = gw.remind

    def slow_remind(invoice_id, subject, note):  # PayPal sandbox latency
        calls.append(invoice_id)
        time.sleep(0.05)
        return real(invoice_id, subject, note)

    monkeypatch.setattr(gw, "remind", slow_remind)
    with ThreadPoolExecutor(8) as pool:
        codes = list(
            pool.map(lambda _: client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code, range(8))
        )
    assert sorted(codes) == [200] + [409] * 7
    assert calls == ["MOCK-1009"]
    assert _reminders_sent(client, "MOCK-1009") == 1
    events = client.get("/api/events").json()["events"]
    assert sum(1 for e in events if e["kind"] == "reminder.sent") == 1
