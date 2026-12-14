"""End-to-end API tests in demo mode with the deterministic AI fallback.

This is the same path a judge takes on first run: zero keys, seeded book,
extract -> create -> chase -> approve -> paid.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings
from billhound.core import dunning
from billhound.core.models import money_text
from billhound.paypal.base import PayPalError

DRAFT = {
    "client_name": "Juniper Design",
    "client_email": "hello@juniperdesign.test",
    "currency": "USD",
    "items": [{"name": "Icon set", "quantity": "1", "unit_amount": "450.00"}],
    "term_days": 7,
}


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
    grades = {c["name"]: (c["grade"], c["score"]) for c in clients}
    # The problem child must grade worse than the dream client. Exact values
    # pin the Laplace-smoothed formula (n+2 denominator), not just the order.
    assert grades["Nimbus Labs"] == ("D", 40)
    assert grades["Maple & Co"] == ("A", 100)
    # Riskiest first
    assert clients[0]["name"] == "Nimbus Labs"


def test_extract_create_send_flow(client):
    r = client.post(
        "/api/invoices/extract",
        json={"text": "Invoice Acme Studios $800 for logo design, net 14, billing@acmestudios.test"},
    )
    assert r.status_code == 200
    x = r.json()
    assert x["source"] == "fallback"  # this fixture has no AI provider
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
    assert len(q2["queue"]) == 2  # only the approved invoice sits out its cooldown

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
    assert r.json()["snoozed_days"] == dunning.MIN_DAYS_BETWEEN_REMINDERS

    # Snoozed: the invoice disappears from the queue instead of re-drafting.
    q2 = client.get("/api/chase/queue").json()
    assert all(i["invoice"]["id"] != inv_id for i in q2["queue"])

    # Still quiet on the last day of the window...
    client.post("/api/demo/advance", json={"days": dunning.MIN_DAYS_BETWEEN_REMINDERS - 1})
    q3 = client.get("/api/chase/queue").json()
    assert all(i["invoice"]["id"] != inv_id for i in q3["queue"])

    # ...and back once the quiet window has passed (demo time travel).
    client.post("/api/demo/advance", json={"days": 1})
    q4 = client.get("/api/chase/queue").json()
    assert any(i["invoice"]["id"] == inv_id for i in q4["queue"])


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


def test_autopilot_run_respects_final_notice_guardrail(client, monkeypatch):
    state = client.app.state.billhound
    delivered = []
    real_remind = state.gateway.remind

    def spy_remind(invoice_id, subject, note):
        delivered.append(invoice_id)
        return real_remind(invoice_id, subject, note)

    monkeypatch.setattr(state.gateway, "remind", spy_remind)
    client.post("/api/settings", json={"autopilot": True})
    queue = client.get("/api/chase/queue").json()["queue"]  # draft pending reminders
    drafted = {i["invoice"]["id"]: i["reminder"]["id"] for i in queue}
    r = client.post("/api/chase/run")
    assert r.status_code == 200
    body = r.json()
    # Seeds: 10d (gentle), 25d (firm), 48d (final) overdue.
    assert body["sent"] == 2
    assert body["skipped_final"] == 1  # final notices are NEVER auto-sent
    assert body["skipped_stale"] == 0 and body["errors"] == []
    # ...and that is what PayPal saw, and what the store recorded.
    assert sorted(delivered) == ["MOCK-1006", "MOCK-1008"]
    assert state.store.get_reminder(drafted["MOCK-1009"]).status == "pending"
    assert state.store.get_reminder(drafted["MOCK-1008"]).status == "sent"
    assert state.store.get_reminder(drafted["MOCK-1006"]).status == "sent"

    # The sends were recorded, so a second tick sends nothing new.
    again = client.post("/api/chase/run").json()
    assert again["sent"] == 0 and again["skipped_final"] == 1
    assert sorted(delivered) == ["MOCK-1006", "MOCK-1008"]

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


# ------------------------------------------- endpoints the UI calls daily --
def test_send_a_draft_then_delete_rules(client):
    draft = client.post("/api/invoices", json={"draft": DRAFT, "send": False})
    assert draft.status_code == 201
    assert draft.json()["status"] == "DRAFT" and draft.json()["pay_link"] is None

    sent = client.post(f"/api/invoices/{draft.json()['id']}/send")
    assert sent.status_code == 200
    assert sent.json()["status"] == "SENT" and sent.json()["pay_link"]

    # PayPal deletes drafts only...
    refused = client.delete(f"/api/invoices/{draft.json()['id']}")
    assert refused.status_code == 422
    assert refused.json()["error"] == "INVALID_INVOICE_STATUS"

    # ...and a deleted draft leaves the book.
    other = client.post("/api/invoices", json={"draft": DRAFT, "send": False}).json()
    assert client.delete(f"/api/invoices/{other['id']}").json() == {"ok": True}
    ids = {i["id"] for i in client.get("/api/invoices").json()["invoices"]}
    assert other["id"] not in ids and draft.json()["id"] in ids


def test_cancel_closes_the_invoice_and_drops_its_drafts(client):
    queue = client.get("/api/chase/queue").json()["queue"]
    rem = next(i["reminder"] for i in queue if i["invoice"]["id"] == "MOCK-1008")
    r = client.post("/api/invoices/MOCK-1008/cancel")
    assert r.status_code == 200
    assert r.json()["status"] == "CANCELLED" and r.json()["due_amount"] == "0.00"
    assert client.app.state.billhound.store.get_reminder(rem["id"]) is None
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 404
    q2 = client.get("/api/chase/queue").json()["queue"]
    assert all(i["invoice"]["id"] != "MOCK-1008" for i in q2)


def test_events_feed_shape_and_limits(client):
    client.post(
        "/api/invoices/extract",
        json={"text": "Invoice Acme Studios $800 for logo design, net 14, billing@acmestudios.test"},
    )
    events = client.get("/api/events?limit=8").json()["events"]
    assert [e["kind"] for e in events] == ["extract", "demo.seeded"]  # newest first
    for e in events:
        assert set(e) == {"ts", "kind", "payload"} and isinstance(e["payload"], dict)
    assert events[1]["payload"] == {"count": 10}

    store = client.app.state.billhound.store
    for _ in range(250):
        store.log_event("test.tick", {})
    assert len(client.get("/api/events").json()["events"]) == 30
    assert len(client.get("/api/events?limit=1000").json()["events"]) == 200  # capped
    for bad in (-1, 0):  # SQLite would read LIMIT -1 as "everything"
        r = client.get(f"/api/events?limit={bad}")
        assert r.status_code == 422
        assert r.json()["error"] == "VALIDATION_ERROR"


def test_index_and_assets_always_revalidate(client):
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.headers["cache-control"] == "no-cache"
    js = client.get("/assets/app.js")
    assert js.status_code == 200
    assert js.headers["cache-control"] == "no-cache"
    # Revalidation stays cheap: the ETag still answers 304.
    again = client.get("/assets/app.js", headers={"If-None-Match": js.headers["etag"]})
    assert again.status_code == 304
    assert again.headers["cache-control"] == "no-cache"


def test_command_show_status_returns_the_dashboard_numbers(client):
    r = client.post("/api/command", json={"text": "how are we doing?"}).json()
    assert r["intent"] == "show_status"
    stats = client.get("/api/stats").json()
    assert r["stats"]["outstanding"] == stats["outstanding"] == "4270.00"
    assert r["stats"]["overdue_amount"] == stats["overdue_amount"]
    assert r["stats"]["overdue_count"] == 3


def test_status_reports_the_active_providers_model(tmp_path):
    settings = load_settings(
        {
            "BILLHOUND_MODE": "demo",
            "BILLHOUND_DB": str(tmp_path / "ollama.db"),
            "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
            "BILLHOUND_OLLAMA_MODEL": "qwen3:8b",
        }
    )
    with TestClient(create_app(settings)) as c:
        s = c.get("/api/status").json()
    assert s["ai_provider"] == "ollama"
    assert s["ai_model"] == "qwen3:8b"  # not the Anthropic default


# ---------------------------------------------------------- error envelope --
ENVELOPE = {"error", "message", "status_code", "debug_id"}


def test_errors_share_one_envelope(client):
    missing = client.post("/api/chase/999999/approve", json={})
    assert missing.status_code == 404
    assert missing.json() == {
        "error": "NOT_FOUND", "message": "reminder not found", "status_code": 404, "debug_id": "",
    }

    rem = client.get("/api/chase/queue").json()["queue"][0]["reminder"]
    assert client.post(f"/api/chase/{rem['id']}/approve", json={}).status_code == 200
    conflict = client.post(f"/api/chase/{rem['id']}/approve", json={})
    assert conflict.status_code == 409
    assert conflict.json()["error"] == "CONFLICT"
    assert conflict.json()["message"] == "reminder is already sent"

    gateway = client.post("/api/invoices/NOPE/send")  # a PayPal-shaped error
    assert gateway.status_code == 404
    assert gateway.json()["error"] == "RESOURCE_NOT_FOUND"
    assert gateway.json()["status_code"] == 404

    unknown_route = client.get("/api/nope")
    assert unknown_route.status_code == 404 and unknown_route.json()["error"] == "NOT_FOUND"

    for r in (missing, conflict, gateway, unknown_route):
        assert set(r.json()) >= ENVELOPE
        assert isinstance(r.json()["message"], str)


def test_validation_errors_read_as_a_sentence(client):
    bad = client.post(
        "/api/invoices",
        json={"draft": {**DRAFT, "items": [{"name": "Retouching", "quantity": "1", "unit_amount": "$800"}]}},
    )
    assert bad.status_code == 422
    body = bad.json()
    assert set(body) == ENVELOPE | {"errors"}
    assert body["error"] == "VALIDATION_ERROR"
    assert body["message"] == "draft.items[0].unit_amount: not a money amount: '$800'"
    assert body["errors"][0]["loc"] == ["body", "draft", "items", 0, "unit_amount"]

    not_json = client.post(
        "/api/invoices", content=b"{nope", headers={"Content-Type": "application/json"}
    )
    assert not_json.json()["message"] == "the request body is not valid JSON"

    tone = client.post("/api/settings", json={"tone": "aggressive"})
    assert tone.status_code == 422 and tone.json()["message"].startswith("tone must be one of")


def test_overlong_note_is_a_short_422_and_nothing_is_sent(client):
    rem = client.get("/api/chase/queue").json()["queue"][0]["reminder"]
    r = client.post(
        f"/api/chase/{rem['id']}/approve", json={"subject": rem["subject"], "note": "x" * 2001}
    )
    assert r.status_code == 422
    assert r.json()["message"] == "note: String should have at most 2000 characters"
    assert "x" * 50 not in r.text  # the note is not echoed back into the toast
    assert client.app.state.billhound.store.get_reminder(rem["id"]).status == "pending"


# ------------------------------------------------------- response contract --
def test_response_shapes_app_js_reads(client):
    """The keys web/app.js consumes; a rename here breaks the UI silently."""
    status = client.get("/api/status").json()
    assert {"mode", "ai_provider", "ai_model", "today", "tone", "autopilot",
            "clock_offset_days", "version"} <= set(status)

    stats = client.get("/api/stats").json()
    assert {"outstanding", "overdue_amount", "overdue_count", "open_count", "collected_30d",
            "avg_days_to_pay", "aging_buckets", "as_of"} <= set(stats)
    assert set(stats["aging_buckets"]) == {"current", "1-7", "8-21", "22-45", "46+"}

    inv = client.get("/api/invoices").json()["invoices"][0]
    assert {"id", "number", "status", "client_name", "client_email", "currency", "total",
            "due_amount", "issue_date", "due_date", "pay_link", "days_overdue",
            "reminders_sent"} <= set(inv)

    assert set(client.get("/api/chase/count").json()) == {"count"}
    queue = client.get("/api/chase/queue").json()
    assert {"queue", "autopilot", "tone"} <= set(queue)
    item = queue["queue"][0]
    assert {"reminder", "invoice", "stage", "reason"} <= set(item)
    assert {"id", "subject", "note", "source", "rationale", "status", "stage"} <= set(item["reminder"])
    assert {"client_name", "due_amount", "currency", "number", "days_overdue",
            "due_date"} <= set(item["invoice"])

    card = client.get("/api/clients").json()["clients"][0]
    assert {"name", "email", "grade", "score", "outstanding", "paid_count", "invoice_count",
            "avg_days_to_pay", "late_ratio", "avg_days_late"} <= set(card)

    brief = client.get("/api/brief").json()
    assert {"headline", "brief_markdown", "actions", "source", "generated_at"} <= set(brief)

    extract = client.post(
        "/api/invoices/extract",
        json={"text": "Invoice Maple & Co $600 for the monthly design retainer, net 30, accounts@mapleco.test"},
    ).json()
    assert {"client_name", "client_email", "currency", "items", "due_days", "due_date", "note",
            "confidence", "missing_fields", "warnings", "source"} <= set(extract)

    assert set(client.post(f"/api/chase/{item['reminder']['id']}/dismiss").json()) == {"ok", "snoozed_days"}
    assert set(client.post("/api/settings", json={"autopilot": True}).json()) == {"tone", "autopilot"}
    run = client.post("/api/chase/run").json()
    assert {"sent", "skipped_final", "skipped_stale", "errors"} <= set(run)
    assert set(client.post("/api/demo/advance", json={"days": 1}).json()) == {"today", "offset_days"}


# ------------------------------------------------------------- brief cache --
def test_brief_follows_same_day_changes(client):
    first = client.get("/api/brief").json()
    assert client.get("/api/brief").json()["generated_at"] == first["generated_at"]

    # A same-day payment changes the numbers: the brief must not contradict the KPIs.
    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1008", "action": "pay"})
    paid = client.get("/api/brief").json()
    stats = client.get("/api/stats").json()
    assert paid["generated_at"] != first["generated_at"]
    assert paid["headline"] == (
        f"You're owed {money_text(stats['outstanding'])} — {money_text(stats['overdue_amount'])} of it is overdue"
    )

    # A new invoice the same day, too.
    client.post("/api/invoices", json={"draft": DRAFT, "send": True})
    invoiced = client.get("/api/brief").json()
    assert invoiced["generated_at"] != paid["generated_at"]
    assert money_text(client.get("/api/stats").json()["outstanding"]) in invoiced["headline"]

    # A sent reminder moves a risk score, which the brief's actions quote.
    rem = client.get("/api/chase/queue").json()["queue"][0]["reminder"]
    client.post(f"/api/chase/{rem['id']}/approve", json={})
    assert client.get("/api/brief").json()["generated_at"] != invoiced["generated_at"]


class _EmptySandboxAccount:
    """Stands in for a sandbox account with no invoices (no network)."""

    def list_invoices(self):
        return []


def test_sandbox_restart_on_a_demo_db_shows_no_demo_data(tmp_path):
    db = str(tmp_path / "shared.db")
    demo_settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": db})
    with TestClient(create_app(demo_settings)) as demo:
        demo_brief = demo.get("/api/brief").json()  # cached for today, at offset 0
        assert demo.get("/api/events").json()["events"]

    sandbox_settings = load_settings(
        {
            "BILLHOUND_MODE": "sandbox",
            "PAYPAL_CLIENT_ID": "fake-id",
            "PAYPAL_CLIENT_SECRET": "fake-secret",
            "BILLHOUND_DB": db,
        }
    )
    app = create_app(sandbox_settings)
    app.state.billhound.gateway = _EmptySandboxAccount()
    with TestClient(app) as sandbox:
        assert sandbox.get("/api/status").json()["mode"] == "sandbox"
        assert sandbox.get("/api/events").json()["events"] == []  # no demo.* activity
        brief = sandbox.get("/api/brief").json()
    assert brief["headline"] != demo_brief["headline"]
    assert brief["headline"] == "All invoices are settled — nothing outstanding"

    # Back in demo mode the simulator book is still there.
    with TestClient(create_app(demo_settings)) as demo:
        assert len(demo.get("/api/invoices").json()["invoices"]) == 10


# --------------------------------------------------------- create and send --
def test_create_and_send_failure_reports_the_created_draft(client, monkeypatch):
    gw = client.app.state.billhound.gateway

    def broken_send(invoice_id):
        raise PayPalError("could not reach PayPal: timed out", name="NETWORK_ERROR", status_code=502)

    monkeypatch.setattr(gw, "send", broken_send)
    r = client.post("/api/invoices", json={"draft": DRAFT, "send": True})
    assert r.status_code == 502
    body = r.json()
    assert body["error"] == "NETWORK_ERROR" and body["status_code"] == 502
    assert body["invoice"]["status"] == "DRAFT"
    assert f"Invoice {body['invoice']['number']} was created" in body["message"]
    assert "instead of creating it again" in body["message"]

    listed = {i["id"]: i for i in client.get("/api/invoices").json()["invoices"]}
    assert listed[body["invoice"]["id"]]["status"] == "DRAFT"
    kinds = [e["kind"] for e in client.get("/api/events").json()["events"]]
    # The simulator's CREATED webhook is delivered once the request has answered.
    assert kinds[:3] == ["webhook.received", "invoice.send_failed", "invoice.created"]


def test_create_and_send_that_went_out_despite_an_error_is_a_success(client, monkeypatch):
    gw = client.app.state.billhound.gateway
    real_send = gw.send

    def send_then_fail(invoice_id):  # e.g. the POST /send worked, the read-back GET did not
        real_send(invoice_id)
        raise PayPalError("could not reach PayPal: reset", name="NETWORK_ERROR", status_code=502)

    monkeypatch.setattr(gw, "send", send_then_fail)
    r = client.post("/api/invoices", json={"draft": DRAFT, "send": True})
    assert r.status_code == 201
    assert r.json()["status"] == "SENT"
