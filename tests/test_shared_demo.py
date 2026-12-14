"""BILLHOUND_SHARED_DEMO=1: one hosted PayPal simulator many visitors share.

- Off by default; on, it is refused outside PayPal simulator mode.
- Idle auto-reset: 30 minutes without a request resets a book something has
  changed; status polls and health checks are not activity.
- Global in-memory rate limits on the busy endpoints (never keyed on
  X-Forwarded-For), answered with the usual error envelope and Retry-After.

Time is a fake monotonic clock, so nothing here sleeps.
"""

from __future__ import annotations

import logging
import threading

import pytest
from fastapi.testclient import TestClient

import billhound.__main__ as entry
from billhound import shared_demo
from billhound.api import create_app
from billhound.config import load_settings
from billhound.shared_demo import LIMITS, SharedDemo, group_for

MINUTE = 60.0


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, minutes: float) -> None:
        self.t += minutes * MINUTE


def _settings(tmp_path, **extra):
    env = {"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db"), **extra}
    return load_settings(env)


@pytest.fixture()
def clock():
    return FakeClock()


@pytest.fixture()
def shared(tmp_path, clock):
    app = create_app(_settings(tmp_path, BILLHOUND_SHARED_DEMO="1"))
    guard = app.state.billhound.shared
    guard.clock = clock
    guard.last_activity = clock()
    with TestClient(app) as c:
        yield c


def _status(client) -> dict:
    return client.get("/api/status").json()


def _advance(client, days=1, **headers):
    return client.post("/api/demo/advance", json={"days": days}, headers=headers)


# ------------------------------------------------------------------ config --
@pytest.mark.parametrize(
    "raw, on",
    [("1", True), ("true", True), ("YES", True), (" on ", True), ("0", False), ("", False), ("off", False)],
)
def test_the_flag_reads_like_a_switch(tmp_path, raw, on):
    assert _settings(tmp_path, BILLHOUND_SHARED_DEMO=raw).shared_demo is on


def test_off_unless_asked_for(tmp_path):
    assert load_settings({}).shared_demo is False
    assert _settings(tmp_path).shared_demo is False


def test_a_junk_value_is_a_config_error_naming_the_variable(tmp_path):
    with pytest.raises(RuntimeError, match=r"^BILLHOUND_SHARED_DEMO='maybe' is not an on/off setting"):
        _settings(tmp_path, BILLHOUND_SHARED_DEMO="maybe")


@pytest.mark.parametrize("mode", [{"BILLHOUND_MODE": "sandbox"}, {}])  # explicit, or auto with keys
def test_a_shared_instance_never_runs_on_a_paypal_account(mode):
    env = {"BILLHOUND_SHARED_DEMO": "1", "PAYPAL_CLIENT_ID": "id", "PAYPAL_CLIENT_SECRET": "secret", **mode}
    with pytest.raises(RuntimeError, match="runs only in PayPal simulator mode: set BILLHOUND_MODE=demo"):
        load_settings(env)


#: Everything load_settings reads, so a developer's shell cannot leak in.
CONFIG_KEYS = (
    "BILLHOUND_HOST", "BILLHOUND_PORT", "PORT", "BILLHOUND_DB", "BILLHOUND_DATA_DIR", "BILLHOUND_MODE",
    "PAYPAL_CLIENT_ID", "PAYPAL_CLIENT_SECRET", "PAYPAL_API_BASE", "PAYPAL_WEBHOOK_ID",
    "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "BILLHOUND_AI_MODEL", "OLLAMA_BASE_URL",
    "BILLHOUND_OLLAMA_MODEL", "BILLHOUND_SHARED_DEMO",
)


def test_billhound_refuses_to_start_a_shared_sandbox(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)  # no stray .env
    for key in CONFIG_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in {
        "BILLHOUND_SHARED_DEMO": "1", "BILLHOUND_MODE": "sandbox",
        "PAYPAL_CLIENT_ID": "id", "PAYPAL_CLIENT_SECRET": "secret",
    }.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(SystemExit) as info:
        entry.main()
    assert info.value.code == 2
    assert "BILLHOUND_SHARED_DEMO=1 runs only in PayPal simulator mode" in capsys.readouterr().err


# ------------------------------------------------------------- off: as before --
def test_without_the_flag_nothing_is_limited_or_announced(tmp_path):
    with TestClient(create_app(_settings(tmp_path))) as c:
        assert _status(c)["shared_demo"] is None
        assert all(_advance(c).status_code == 200 for _ in range(LIMITS["demo"][0] + 5))
        assert c.app.state.billhound.shared is None


def test_without_the_flag_a_manual_reset_keeps_the_settings(tmp_path):
    with TestClient(create_app(_settings(tmp_path))) as c:
        c.post("/api/settings", json={"autopilot": True, "tone": "firm"})
        c.post("/api/demo/reset")
        s = _status(c)
    assert (s["autopilot"], s["tone"]) == (True, "firm")


# ---------------------------------------------------------------- status --
def test_status_announces_the_shared_demo(shared):
    s = _status(shared)["shared_demo"]
    assert s["idle_reset_minutes"] == 30
    assert (s["idle_resets"], s["last_idle_reset_at"]) == (0, None)
    assert s["limits"]["demo"] == {
        "requests": 20, "per_seconds": 60, "covers": "time travel, resets and simulated payments",
    }
    assert set(s["limits"]) == {"demo", "ai", "chase_queue", "chase_run", "webhook"}


# ------------------------------------------------------------ rate limits --
@pytest.mark.parametrize(
    "method, path, query, group",
    [
        ("POST", "/api/demo/advance", b"", "demo"),
        ("POST", "/api/demo/reset", b"", "demo"),
        ("POST", "/api/demo/simulate", b"", "demo"),
        ("POST", "/api/invoices/extract", b"", "ai"),
        ("POST", "/api/command", b"", "ai"),
        ("POST", "/api/chase/17/redraft", b"", "ai"),
        ("GET", "/api/brief", b"force=true", "ai"),
        ("GET", "/api/brief", b"force=1", "ai"),
        ("GET", "/api/brief", b"", None),  # a cached brief costs nothing
        ("GET", "/api/brief", b"force=false", None),
        ("GET", "/api/chase/queue", b"", "chase_queue"),
        ("POST", "/api/chase/run", b"", "chase_run"),
        ("POST", "/webhooks/paypal", b"", "webhook"),
        ("GET", "/api/status", b"", None),
        ("GET", "/api/invoices", b"", None),
        ("POST", "/api/chase/17/approve", b"", None),
        ("POST", "/api/invoices", b"", None),
    ],
)
def test_which_requests_are_limited(method, path, query, group):
    assert group_for(method, path, query) == group


def test_time_travel_is_limited_for_everyone_at_once(shared, clock):
    limit = LIMITS["demo"][0]
    # Different X-Forwarded-For values are one visitor as far as the limit goes.
    codes = [_advance(shared, **{"X-Forwarded-For": f"203.0.113.{i}"}).status_code for i in range(limit)]
    assert codes == [200] * limit
    refused = _advance(shared, **{"X-Forwarded-For": "198.51.100.7"})
    assert refused.status_code == 429
    body = refused.json()
    assert (body["error"], body["status_code"]) == ("RATE_LIMITED", 429)
    assert body["message"].startswith(
        "Shared demo limit: 20 requests a minute for time travel, resets and simulated payments, "
        "across all visitors. Try again in "
    )
    assert refused.headers["retry-after"] == "60"
    assert _status(shared)["clock_offset_days"] == limit  # the refused one changed nothing

    clock.advance(0.5)
    assert _advance(shared).headers["retry-after"] == "30"  # still the same window
    clock.advance(0.5)
    assert _advance(shared).status_code == 200  # the window slid past the first requests


def test_status_polls_and_other_groups_are_never_held_back(shared):
    for _ in range(LIMITS["demo"][0]):
        _advance(shared)
    assert _advance(shared).status_code == 429
    assert all(shared.get("/api/status").status_code == 200 for _ in range(100))
    extract = shared.post("/api/invoices/extract", json={"text": "Invoice Acme Studios $800, net 14, billing@acmestudios.test"})
    assert extract.status_code == 200


def test_ai_drafting_autopilot_and_brief_regeneration_are_limited(shared):
    text = {"text": "Invoice Acme Studios $800 for logo design, net 14, billing@acmestudios.test"}
    for _ in range(LIMITS["ai"][0]):
        assert shared.post("/api/invoices/extract", json=text).status_code == 200
    assert shared.post("/api/command", json=text).status_code == 429  # same group as extraction
    assert shared.get("/api/brief", params={"force": "true"}).status_code == 429
    assert shared.get("/api/brief").status_code == 200  # the cached brief is free

    for _ in range(LIMITS["chase_run"][0]):
        assert shared.post("/api/chase/run").status_code == 409  # autopilot is off: still counted
    assert shared.post("/api/chase/run").status_code == 429


def test_a_refused_cross_site_request_uses_up_nothing(shared):
    evil = {"Origin": "https://evil.example"}
    assert all(_advance(shared, **evil).status_code == 403 for _ in range(30))
    assert all(_advance(shared).status_code == 200 for _ in range(LIMITS["demo"][0]))


def test_the_simulators_webhooks_still_arrive(shared):
    shared.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"})
    assert _status(shared)["webhooks"]["seq"] >= 1


# -------------------------------------------------------------- idle reset --
def _lived_in(client) -> None:
    """What a visitor leaves behind: a sent reminder, settings, a week of time travel."""
    queue = client.get("/api/chase/queue").json()["queue"]
    acme = next(i for i in queue if i["invoice"]["id"] == "MOCK-1006")
    assert client.post(f"/api/chase/{acme['reminder']['id']}/approve", json={}).status_code == 200
    client.post("/api/settings", json={"autopilot": True, "tone": "firm"})
    _advance(client, 7)
    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1008", "action": "pay"})


def test_a_fresh_book_is_left_alone_however_long_it_sits(shared, clock):
    for _ in range(6):
        clock.advance(31)
        s = _status(shared)
    assert (s["book_generation"], s["shared_demo"]["idle_resets"]) == (0, 0)


def test_thirty_idle_minutes_reset_a_lived_in_book(shared, clock):
    _lived_in(shared)
    clock.advance(29)
    for _ in range(10):  # an open tab's polls and the health check: not activity
        assert _status(shared)["clock_offset_days"] == 7
    clock.advance(1)
    s = _status(shared)  # the first request after 30 idle minutes resets first

    assert s["clock_offset_days"] == 0
    assert (s["autopilot"], s["tone"]) == (False, "neutral")
    assert s["book_generation"] == 1
    assert s["shared_demo"]["idle_resets"] == 1 and s["shared_demo"]["last_idle_reset_at"]
    invoices = {i["id"]: i for i in shared.get("/api/invoices").json()["invoices"]}
    assert invoices["MOCK-1008"]["status"] == "SENT"  # the simulated payment is gone
    assert all(i["reminders_sent"] == 0 for i in invoices.values())
    queue = {i["invoice"]["id"]: i["stage"] for i in shared.get("/api/chase/queue").json()["queue"]}
    assert queue == {"MOCK-1006": "gentle", "MOCK-1008": "firm", "MOCK-1009": "final"}  # day 0 again

    log = shared.get("/api/activity").json()["events"]
    reset = [e for e in log if e["kind"] == "demo.reset"]
    assert len(reset) == 1 and reset[0]["actor"] == "simulator"
    assert reset[0]["payload"] == {"count": 10, "reason": "idle", "idle_minutes": 30}


def test_any_request_by_a_person_restarts_the_idle_timer(shared, clock):
    _lived_in(shared)
    clock.advance(20)
    shared.get("/api/invoices")  # someone is reading the dashboard
    clock.advance(25)
    assert _status(shared)["book_generation"] == 0
    clock.advance(5)
    assert _status(shared)["book_generation"] == 1


def test_reading_after_a_reset_never_sets_off_another(shared, clock):
    _lived_in(shared)
    clock.advance(31)
    assert _status(shared)["book_generation"] == 1
    for _ in range(3):  # the open tab reloads what it shows, then sits there
        shared.get("/api/stats")
        shared.get("/api/invoices")
        shared.get("/api/chase/queue")
        clock.advance(31)
        s = _status(shared)
    assert (s["book_generation"], s["shared_demo"]["idle_resets"]) == (1, 1)


def test_the_reset_button_restores_settings_and_leaves_a_fresh_book(shared, clock):
    shared.post("/api/settings", json={"autopilot": True, "tone": "friendly"})
    body = shared.post("/api/demo/reset").json()
    s = _status(shared)
    assert (s["autopilot"], s["tone"]) == (False, "neutral")
    assert body["book_generation"] == s["book_generation"] == 1
    clock.advance(31)
    assert _status(shared)["shared_demo"]["idle_resets"] == 0  # nothing to reset


def test_a_book_left_over_from_an_earlier_run_is_reset_after_the_first_idle_period(tmp_path, clock):
    with TestClient(create_app(_settings(tmp_path))) as c:  # an earlier run, not shared
        _advance(c, 7)
    app = create_app(_settings(tmp_path, BILLHOUND_SHARED_DEMO="1"))
    guard = app.state.billhound.shared
    guard.clock, guard.last_activity = clock, clock()
    assert guard.book_changed  # nobody knows what that run left behind
    with TestClient(app) as c:
        clock.advance(31)
        s = _status(c)
    assert (s["clock_offset_days"], s["shared_demo"]["idle_resets"]) == (0, 1)


def test_a_failed_reset_is_logged_and_the_request_still_served(shared, clock, caplog, monkeypatch):
    _lived_in(shared)
    state = shared.app.state.billhound

    def broken(**_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(state, "reset_demo_book", broken)
    clock.advance(31)
    with caplog.at_level(logging.WARNING, logger="billhound.shared_demo"):
        response = shared.get("/api/status")
    assert response.status_code == 200
    assert response.json()["shared_demo"]["idle_resets"] == 0
    assert "shared demo idle reset failed: OSError" in caplog.text


def test_two_requests_that_find_it_due_reset_once():
    clock = FakeClock()
    calls = []
    started = threading.Event()

    def slow_reset():
        calls.append(1)
        started.wait(0.2)

    guard = SharedDemo(slow_reset, clock=clock)
    clock.advance(31)
    threads = [threading.Thread(target=guard.reset_if_idle) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert calls == [1] and guard.idle_resets == 1


def test_idle_time_is_real_time_not_the_demo_clock(shared, clock):
    # Time travel moves invoices a week; it does not make the instance idle.
    _lived_in(shared)
    _advance(shared, 120)
    assert _status(shared)["book_generation"] == 0


def test_the_module_default_matches_the_status():
    assert shared_demo.IDLE_RESET_MINUTES == 30
    assert SharedDemo(lambda: None).status()["idle_reset_minutes"] == 30
