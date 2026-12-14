"""The Scoreboard page's API: GET /api/scoreboard (core/scoreboard.py).

Who still owes what, one row per client: outstanding, overdue, paid in the
last 30 days, lateness, grade and the next action. The scoreboard applies the
dashboard's own money rules and the chase queue's own policy verdicts, so these
tests hold it to both: its totals equal /api/stats to the cent at every step of
the demo story, and each client's next action is the chase queue's verdict on
that client's invoices. It only reads, in PayPal simulator mode and sandbox
mode alike.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings
from billhound.core import dunning, scoreboard
from billhound.core.models import Invoice
from billhound.core.store import Store

from .conftest import make_invoice
from .test_remind_retry import FakePayPal, sandbox_app

TODAY = date(2026, 11, 4)


@pytest.fixture()
def client(tmp_path):
    settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")})
    with TestClient(create_app(settings)) as c:
        yield c


def _board(client) -> dict:
    r = client.get("/api/scoreboard")
    assert r.status_code == 200, r.text
    return r.json()


def _rows(board: dict) -> dict[str, dict]:
    return {row["name"]: row for row in board["clients"]}


def _today(client) -> date:
    return date.fromisoformat(client.get("/api/status").json()["today"])


def _on(d: date) -> str:
    return f"{d:%b} {d.day}"


def _approve(client, number: str) -> None:
    item = next(i for i in client.get("/api/chase/queue").json()["queue"] if i["invoice"]["number"] == number)
    assert client.post(f"/api/chase/{item['reminder']['id']}/approve", json={}).status_code == 200


def _assert_agrees_with_the_dashboard(client) -> dict:
    """Σ rows = totals = /api/stats, and every row adds up, all in Decimal."""
    board, stats = _board(client), client.get("/api/stats").json()
    totals = board["totals"]
    for field in scoreboard.MONEY_FIELDS:
        assert sum(Decimal(r[field]) for r in board["clients"]) == Decimal(totals[field]), field
    assert totals["outstanding"] == stats["outstanding"]
    assert totals["overdue"] == stats["overdue_amount"]
    assert totals["overdue_count"] == stats["overdue_count"]
    assert totals["paid_30d"] == stats["collected_30d"]
    assert totals["current"] == stats["aging_buckets"]["current"]
    for r in board["clients"]:
        assert Decimal(r["billed"]) == Decimal(r["paid"]) + Decimal(r["outstanding"]), r["name"]
        assert Decimal(r["outstanding"]) == Decimal(r["overdue"]) + Decimal(r["current"]), r["name"]
        for field in scoreboard.MONEY_FIELDS:  # exact two-decimal strings, never floats
            assert isinstance(r[field], str) and r[field] == f"{Decimal(r[field]):.2f}", (r["name"], field)
    return board


def _assert_next_actions_match_the_chase_queue(client) -> None:
    """For every client with an invoice in today's chase queue, the next action
    is the queue's most urgent invoice of that client, with the same stage."""
    board = _board(client)
    rows = {r["email"]: r for r in board["clients"]}
    first: dict[str, dict] = {}
    for item in client.get("/api/chase/queue").json()["queue"]:  # most urgent first
        first.setdefault(item["invoice"]["client_email"].lower(), item)
    assert first, "the story always has something in the queue"
    for email, item in first.items():
        action = rows[email]["next_action"]
        assert action["invoice_id"] == item["invoice"]["id"], email
        assert action["stage"] == item["stage"]
        assert action["kind"] == ("approve_final" if item["stage"] == "final" else "send_reminder")
        assert action["decision"] == item["decision"]  # the very same verdict, rule by rule
    for email, row in rows.items():
        if email not in first:
            assert row["next_action"]["kind"] not in scoreboard.DUE_TODAY, email


# ------------------------------------------------------- the seeded book --
def test_day_zero_scoreboard_pins_the_seeded_book(client):
    board = _board(client)
    today = _today(client)
    assert (board["as_of"], board["mode"], board["gateway"]) == (today.isoformat(), "demo", "simulator")
    assert (board["currency"], board["paid_window_days"]) == ("USD", 30)
    assert [r["name"] for r in board["clients"]] == ["Nimbus Labs", "Acme Studios", "Juniper Design", "Maple & Co"]
    money = {
        r["name"]: tuple(r[f] for f in ("billed", "paid", "outstanding", "overdue", "current", "paid_30d"))
        for r in board["clients"]
    }
    assert money == {
        "Nimbus Labs": ("4250.00", "2100.00", "2150.00", "2150.00", "0.00", "0.00"),
        "Acme Studios": ("2200.00", "1400.00", "800.00", "800.00", "0.00", "450.00"),
        "Juniper Design": ("720.00", "0.00", "720.00", "0.00", "720.00", "0.00"),
        "Maple & Co": ("3200.00", "2600.00", "600.00", "0.00", "600.00", "2600.00"),
    }
    lateness = {
        r["name"]: (r["grade"], r["score"], r["avg_days_late"], r["late_count"], r["ratio_sample"],
                    r["overdue_count"], r["oldest_overdue_days"])
        for r in board["clients"]
    }
    assert lateness == {
        "Nimbus Labs": ("D", 40, 25.0, 1, 1, 2, 48),
        "Acme Studios": ("D", 53, 10.0, 2, 2, 1, 10),
        "Juniper Design": ("B", 75, 0.0, 0, 0, 0, 0),  # no history: the UI says so
        "Maple & Co": ("A", 100, 0.0, 0, 2, 0, 0),     # paid twice, never late
    }
    rows = _rows(board)
    nimbus = rows["Nimbus Labs"]["next_action"]
    assert (nimbus["kind"], nimbus["label"], nimbus["number"], nimbus["stage"]) == (
        "approve_final", "Approve final notice · 1009", "1009", "final")
    assert (nimbus["needs_you"], nimbus["due_today"], nimbus["more"], nimbus["also"]) == (
        True, True, 1, ["Send firm reminder · 1008"])
    assert nimbus["decision"]["requires_approval"] is True and nimbus["decision"]["days_overdue"] == 48
    acme = rows["Acme Studios"]["next_action"]
    assert (acme["kind"], acme["label"], acme["needs_you"], acme["due_today"], acme["more"]) == (
        "send_reminder", "Send gentle reminder · 1006", False, True, 0)
    juniper = rows["Juniper Design"]["next_action"]
    due = today + timedelta(days=3)
    assert (juniper["kind"], juniper["label"], juniper["on"]) == (
        "not_due", f"Not due until {_on(due)} · 1010", due.isoformat())
    maple = rows["Maple & Co"]["next_action"]
    assert (maple["kind"], maple["on"]) == ("not_due", (today + timedelta(days=25)).isoformat())
    assert board["totals"] == {
        "clients": 4, "currency": "USD",
        "billed": "10370.00", "paid": "6100.00", "outstanding": "4270.00", "overdue": "2950.00",
        "current": "1320.00", "paid_30d": "3050.00",
        "owing": 4, "overdue_clients": 2, "overdue_count": 3, "needs_you": 1, "due_today": 2,
    }


def test_totals_and_next_actions_hold_along_the_demo_story(client):
    """Day 0, Acme approved, +7 days, autopilot, a part payment, a payment in
    full: at every step the scoreboard agrees with the dashboard to the cent
    and with the chase queue on what happens next."""
    today = _today(client)
    _assert_agrees_with_the_dashboard(client)
    _assert_next_actions_match_the_chase_queue(client)

    _approve(client, "1006")
    board = _assert_agrees_with_the_dashboard(client)
    acme = _rows(board)["Acme Studios"]["next_action"]
    nudge = today + timedelta(days=dunning.MIN_DAYS_BETWEEN_REMINDERS)
    assert (acme["kind"], acme["label"], acme["on"], acme["needs_you"]) == (
        "wait", f"Next nudge {_on(nudge)} · 1006", nudge.isoformat(), False)
    assert acme["decision"]["stop"] == "frequency_cap"

    assert client.post("/api/demo/advance", json={"days": 7}).status_code == 200
    board = _assert_agrees_with_the_dashboard(client)
    _assert_next_actions_match_the_chase_queue(client)
    actions = {r["name"]: (r["next_action"]["kind"], r["next_action"]["label"]) for r in board["clients"]}
    assert actions == {  # all three stages at once, one client each (tests/test_demo_story.py)
        "Nimbus Labs": ("approve_final", "Approve final notice · 1009"),
        "Acme Studios": ("send_reminder", "Send firm reminder · 1006"),
        "Juniper Design": ("send_reminder", "Send gentle reminder · 1010"),
        "Maple & Co": ("not_due", f"Not due until {_on(today + timedelta(days=25))} · 1003"),
    }
    assert _rows(board)["Nimbus Labs"]["next_action"]["also"] == ["Approve final notice · 1008"]
    assert (board["totals"]["overdue"], board["totals"]["paid_30d"]) == ("3670.00", "1850.00")

    assert client.post("/api/settings", json={"autopilot": True}).status_code == 200
    client.get("/api/chase/queue")  # drafts what autopilot sends
    assert client.post("/api/chase/run").json()["sent"] == 2
    board = _assert_agrees_with_the_dashboard(client)
    waits = {r["name"]: r["next_action"]["kind"] for r in board["clients"]}
    assert waits["Acme Studios"] == waits["Juniper Design"] == "wait"
    assert waits["Nimbus Labs"] == "approve_final"  # final notices wait for a human

    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1008", "action": "partial", "fraction": 0.5})
    board = _assert_agrees_with_the_dashboard(client)
    nimbus = _rows(board)["Nimbus Labs"]
    assert (nimbus["paid"], nimbus["outstanding"], nimbus["overdue"]) == ("2975.00", "1275.00", "1275.00")

    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1008", "action": "pay"})
    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1009", "action": "pay"})
    board = _assert_agrees_with_the_dashboard(client)
    nimbus = _rows(board)["Nimbus Labs"]
    assert (nimbus["outstanding"], nimbus["paid_30d"], nimbus["next_action"]["kind"]) == ("0.00", "2150.00", "paid_up")
    assert nimbus["next_action"]["label"] == "All paid up" and nimbus["owes"] is False
    assert board["clients"][-1]["name"] == "Nimbus Labs"  # owes nothing now: last


def test_the_scoreboard_only_reads(client):
    """Opening it drafts no reminder (no AI call) and logs nothing."""
    store = client.app.state.billhound.store
    events = len(store.activity(2000))
    _board(client)
    _board(client)
    assert store.reminders_by_status("pending") == []
    assert len(store.activity(2000)) == events
    client.get("/api/chase/queue")  # the chase queue, by contrast, drafts
    assert len(store.reminders_by_status("pending")) == 3


def test_sandbox_mode_serves_the_same_board(tmp_path):
    fake = FakePayPal()
    with sandbox_app(tmp_path, fake) as (client, _store):
        board = _board(client)
    assert (board["mode"], board["gateway"], board["currency"]) == ("sandbox", "sandbox", "USD")
    (row,) = board["clients"]
    assert (row["name"], row["email"]) == ("Acme Co", "billing@acme.example.com")
    assert (row["outstanding"], row["overdue"], row["paid_30d"], row["oldest_overdue_days"]) == ("800.00", "800.00", "0.00", 5)
    assert (row["next_action"]["kind"], row["next_action"]["label"]) == ("send_reminder", "Send gentle reminder · 0042")
    assert fake.reminds == 0  # reading the board reminds nobody


# ------------------------------------------------------- the pure rules --
def _paid(id: str, total: str, *, paid_days_ago: int, due_days_ago: int = 10, **kw) -> Invoice:
    paid = datetime.combine(TODAY - timedelta(days=paid_days_ago), datetime.min.time(), timezone.utc).replace(hour=12)
    return make_invoice(id=id, number=id, status="PAID", total=total, due_amount="0.00",
                        due_date=TODAY - timedelta(days=due_days_ago), paid_at=paid, **kw)


def _board_for(invoices, store: Store, *, sent=None, skipped=None) -> dict:
    store.replace_all_invoices(invoices)
    return scoreboard.build(store.all_invoices(), store.client_stats(TODAY), sent or {}, TODAY, skipped)


def test_a_part_payment_is_paid_and_the_rest_owed(store):
    inv = make_invoice(id="P1", number="0101", status="PARTIALLY_PAID", total="1000.00", due_amount="400.00",
                       due_date=TODAY - timedelta(days=20))
    (row,) = _board_for([inv], store)["clients"]
    assert (row["billed"], row["paid"], row["outstanding"], row["overdue"], row["current"]) == (
        "1000.00", "600.00", "400.00", "400.00", "0.00")
    assert (row["next_action"]["kind"], row["next_action"]["stage"]) == ("send_reminder", "firm")


def test_a_payment_pending_review_is_owed_but_never_overdue(store):
    inv = make_invoice(id="P2", number="0102", status="PAYMENT_PENDING", total="500.00",
                       due_date=TODAY - timedelta(days=12))
    (row,) = _board_for([inv], store)["clients"]
    assert (row["outstanding"], row["overdue"], row["current"]) == ("500.00", "0.00", "500.00")
    action = row["next_action"]
    assert (action["kind"], action["label"], action["needs_you"]) == ("pending", "Payment pending · 0102", False)
    assert action["decision"]["stop"] == "status"


def test_the_hard_cap_means_call_them(store):
    inv = make_invoice(id="P3", number="0103", due_date=TODAY - timedelta(days=40))
    sent = {"P3": {"count": dunning.MAX_REMINDERS, "last_sent_at": datetime(2026, 10, 20, tzinfo=timezone.utc)}}
    (row,) = _board_for([inv], store, sent=sent)["clients"]
    action = row["next_action"]
    assert (action["kind"], action["label"], action["needs_you"], action["due_today"]) == (
        "call", "Call them · 0103", True, False)
    assert action["detail"][0] == "max reminders reached — time for a phone call or collections"


def test_a_skipped_draft_snoozes_the_next_nudge(store):
    inv = make_invoice(id="P4", number="0104", due_date=TODAY - timedelta(days=6))
    skipped = {"P4": datetime.combine(TODAY - timedelta(days=1), datetime.min.time()).astimezone()}
    (row,) = _board_for([inv], store, skipped=skipped)["clients"]
    back = TODAY + timedelta(days=dunning.MIN_DAYS_BETWEEN_REMINDERS - 1)
    action = row["next_action"]
    assert (action["kind"], action["on"], action["label"]) == ("wait", back.isoformat(), f"Next nudge {_on(back)} · 0104")
    assert action["decision"]["stop"] == "snooze"


def test_drafts_bill_nobody_and_ask_to_be_sent(store):
    inv = make_invoice(id="P5", number="0105", status="DRAFT", total="300.00")
    (row,) = _board_for([inv], store)["clients"]
    assert (row["billed"], row["outstanding"], row["owes"]) == ("0.00", "0.00", False)
    assert (row["next_action"]["kind"], row["next_action"]["label"], row["next_action"]["decision"]) == (
        "send_draft", "Send draft 0105", None)


def test_settled_and_dateless_invoices(store):
    rows = _rows(_board_for([
        _paid("S1", "250.00", paid_days_ago=3, client_name="Paid Co", client_email="ap@paid.test"),
        make_invoice(id="S2", number="0202", status="CANCELLED", client_name="Gone Co", client_email="ap@gone.test"),
        make_invoice(id="S3", number="0203", due_date=None, client_name="Open Co", client_email="ap@open.test"),
        make_invoice(id="S4", number="0204", due_amount="0.00", client_name="Zero Co", client_email="ap@zero.test",
                     due_date=TODAY - timedelta(days=9)),
    ], store))
    assert (rows["Paid Co"]["next_action"]["kind"], rows["Paid Co"]["next_action"]["label"]) == ("paid_up", "All paid up")
    assert (rows["Gone Co"]["next_action"]["kind"], rows["Gone Co"]["billed"]) == ("nothing_owed", "0.00")
    assert rows["Open Co"]["next_action"]["kind"] == "no_due_date"
    assert (rows["Open Co"]["outstanding"], rows["Open Co"]["overdue"]) == ("800.00", "0.00")
    # An open invoice with nothing left due asks nothing and is not overdue.
    assert (rows["Zero Co"]["next_action"]["kind"], rows["Zero Co"]["overdue"]) == ("nothing_owed", "0.00")


def test_the_most_urgent_invoice_wins_and_the_rest_are_counted(store):
    invoices = [
        make_invoice(id="U1", number="0301", total="100.00", due_date=TODAY - timedelta(days=5)),
        make_invoice(id="U2", number="0302", total="200.00", due_date=TODAY - timedelta(days=20)),
        make_invoice(id="U3", number="0303", total="300.00", due_date=TODAY - timedelta(days=40)),
        make_invoice(id="U4", number="0304", total="400.00", due_date=TODAY + timedelta(days=9)),
    ]
    (row,) = _board_for(invoices, store)["clients"]
    action = row["next_action"]
    assert (action["kind"], action["number"], action["more"]) == ("approve_final", "0303", 2)
    assert action["also"] == ["Send firm reminder · 0302", "Send gentle reminder · 0301"]
    assert (row["overdue_count"], row["oldest_overdue_days"], row["overdue"], row["current"]) == (3, 40, "600.00", "400.00")


def test_paid_in_the_last_thirty_days_is_the_dashboards_window(store):
    invoices = [
        _paid("W1", "100.00", paid_days_ago=30),  # the window's last day: in
        _paid("W2", "200.00", paid_days_ago=31),  # out
        _paid("W3", "400.00", paid_days_ago=0),
    ]
    (row,) = _board_for(invoices, store)["clients"]
    assert (row["paid_30d"], row["paid"]) == ("500.00", "700.00")
    assert store.stats(TODAY)["collected_30d"] == "500.00"


def test_currencies_are_never_added_together(store):
    eur = make_invoice(id="M1", number="0401", total="90.00", client_name="Mixed Co", client_email="ap@mixed.test")
    eur.currency = "EUR"
    invoices = [
        make_invoice(id="M2", number="0402", total="100.00", client_name="Mixed Co", client_email="AP@mixed.test"),
        eur,
        make_invoice(id="M3", number="0403", total="50.00", client_name="Plain Co", client_email="ap@plain.test"),
    ]
    board = _board_for(invoices, store)
    rows = _rows(board)
    mixed = rows["Mixed Co"]
    assert (mixed["currency"], mixed["currencies"], mixed["owes"], mixed["has_overdue"]) == (None, ["EUR", "USD"], True, True)
    assert all(mixed[f] is None for f in scoreboard.MONEY_FIELDS)
    assert (rows["Plain Co"]["currency"], rows["Plain Co"]["outstanding"]) == ("USD", "50.00")
    assert board["currency"] is None and all(board["totals"][f] is None for f in scoreboard.MONEY_FIELDS)
    assert (board["totals"]["owing"], board["totals"]["overdue_count"]) == (2, 3)
    assert [r["name"] for r in board["clients"]] == ["Plain Co", "Mixed Co"]  # no sums: listed last


def test_the_verdicts_are_the_chase_plans_own(store):
    """decisions_for judges each open invoice with plan_book's exact inputs."""
    invoices = [
        make_invoice(id="V1", number="0501", due_date=TODAY - timedelta(days=3)),
        make_invoice(id="V2", number="0502", due_date=TODAY - timedelta(days=33)),
        make_invoice(id="V3", number="0503", due_date=TODAY - timedelta(days=16)),
    ]
    sent = {"V3": {"count": 2, "last_sent_at": datetime(2026, 11, 2, 9, tzinfo=timezone.utc)}}
    queue, held = dunning.plan_book(invoices, sent, TODAY)
    ours = scoreboard.decisions_for(invoices, sent, TODAY)
    planned = {p["invoice"].id: p["decision"] for p in queue + held}
    assert planned.keys() == ours.keys() == {"V1", "V2", "V3"}
    assert all(ours[i] == planned[i] for i in planned)


def test_action_kinds_sort_most_urgent_first():
    """The Next action column sorts by this order: what only you can do, then
    what is due today, then what merely waits."""
    assert list(scoreboard.ACTIONS[:3]) == ["approve_final", "call", "send_reminder"]
    assert scoreboard.ACTIONS[-2:] == ("paid_up", "nothing_owed")
    assert scoreboard.NEEDS_YOU == {"approve_final", "call"}
    assert scoreboard.DUE_TODAY == {"approve_final", "send_reminder"}
