"""The locked reminder caps, driven end to end through the API.

The 4-day frequency cap, the 5-reminder hard cap and the 4-day dismiss
snooze, each asserted at its exact boundary in demo time, plus the rule that
only *sent* reminders count toward the caps.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings
from billhound.core.clock import Clock
from billhound.core.dunning import MAX_REMINDERS, MIN_DAYS_BETWEEN_REMINDERS

# Seeded Acme Studios invoice 1006: 10 days overdue on day 0 (gentle stage).
TARGET = "MOCK-1006"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Freeze the wall clock (the demo offset still applies) so the day
    # boundaries can't shift if the run crosses a real midnight.
    frozen = datetime(2026, 11, 4, 12, 0).astimezone()
    monkeypatch.setattr(Clock, "now", lambda self: frozen + timedelta(days=self.offset_days))
    settings = load_settings(
        {"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")}
    )
    with TestClient(create_app(settings)) as c:
        yield c


def _queue(client) -> dict[str, dict]:
    """Today's chase queue by invoice id; the pure badge count must agree."""
    queue = client.get("/api/chase/queue").json()["queue"]
    assert client.get("/api/chase/count").json()["count"] == len(queue)
    return {item["invoice"]["id"]: item for item in queue}


def _advance(client, days: int) -> None:
    assert client.post("/api/demo/advance", json={"days": days}).status_code == 200


def _reminders_sent(client, invoice_id: str) -> int:
    invoices = client.get("/api/invoices").json()["invoices"]
    return next(i for i in invoices if i["id"] == invoice_id)["reminders_sent"]


def test_frequency_cap_and_hard_cap_through_the_api(client):
    ordinals = ["1st", "2nd", "3rd", "4th", "5th"]
    assert len(ordinals) == MAX_REMINDERS
    for sent, ordinal in enumerate(ordinals, start=1):
        item = _queue(client)[TARGET]
        assert f"{ordinal} nudge" in item["reason"]
        approve = client.post(f"/api/chase/{item['reminder']['id']}/approve", json={})
        assert approve.status_code == 200
        assert _reminders_sent(client, TARGET) == sent

        # Frequency cap, measured from the latest send: still out the same
        # day and on day 3, eligible again on day 4.
        assert TARGET not in _queue(client)
        _advance(client, MIN_DAYS_BETWEEN_REMINDERS - 1)
        assert TARGET not in _queue(client)
        _advance(client, 1)

    # Day 4 after the 5th send: the frequency cap would allow it, the hard
    # cap does not, and it never comes back.
    assert TARGET not in _queue(client)
    _advance(client, 30)
    assert TARGET not in _queue(client)
    assert _reminders_sent(client, TARGET) == MAX_REMINDERS


def test_dismiss_snoozes_for_exactly_four_days(client):
    rem = _queue(client)[TARGET]["reminder"]
    dismissed = client.post(f"/api/chase/{rem['id']}/dismiss")
    assert dismissed.status_code == 200
    assert dismissed.json()["snoozed_days"] == MIN_DAYS_BETWEEN_REMINDERS

    assert TARGET not in _queue(client)
    _advance(client, MIN_DAYS_BETWEEN_REMINDERS - 1)
    assert TARGET not in _queue(client)
    _advance(client, 1)
    assert TARGET in _queue(client)


def test_dismissed_and_redrafted_drafts_are_not_counted_as_sent(client):
    first = _queue(client)[TARGET]["reminder"]
    assert client.post(f"/api/chase/{first['id']}/redraft").status_code == 200
    fresh = _queue(client)[TARGET]["reminder"]
    assert fresh["id"] != first["id"]
    assert client.post(f"/api/chase/{fresh['id']}/dismiss").status_code == 200
    assert _reminders_sent(client, TARGET) == 0

    # Once the snooze ends it is still the invoice's first nudge.
    _advance(client, MIN_DAYS_BETWEEN_REMINDERS)
    assert "1st nudge" in _queue(client)[TARGET]["reason"]
    assert _reminders_sent(client, TARGET) == 0
