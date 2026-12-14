"""Check the README examples against the application and its synthetic invoices."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from billhound.ai import fallback
from billhound.api import create_app
from billhound.config import load_settings
from billhound.paypal.base import PayPalError

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


README = _read("README.md")
NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


@pytest.fixture()
def client(tmp_path):
    settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")})
    with TestClient(create_app(settings)) as c:
        yield c


def _queue(client: TestClient) -> list[dict]:
    return client.get("/api/chase/queue").json()["queue"]


def _buckets(client: TestClient) -> dict:
    return client.get("/api/stats").json()["aging_buckets"]


# ------------------------------------------------------- README speed-run --
def test_one_week_of_time_travel_shows_all_three_stages_at_once(client):
    # Step 2 approves a drafted reminder; step 3 clicks +7 days.
    client.post(f"/api/chase/{_queue(client)[0]['reminder']['id']}/approve")
    before = _buckets(client)

    client.post("/api/demo/advance", json={"days": 7})
    queue = _queue(client)
    stages = {item["invoice"]["number"]: item["stage"] for item in queue}
    # Juniper's first invoice slips past due; Acme -> firm; Nimbus -> final (x2).
    assert stages == {"1010": "gentle", "1006": "firm", "1008": "final", "1009": "final"}
    by_stage = {item["stage"]: item["invoice"]["client_name"] for item in queue}
    assert by_stage == {"gentle": "Juniper Design", "firm": "Acme Studios", "final": "Nimbus Labs"}
    after = _buckets(client)
    assert after != before and after["1-7"] == "720.00"  # the aging chart moves too


def test_docs_name_the_send_button_by_its_real_label():
    label = re.search(r'"(Create & send[^"]*)"', _read("web/app.js")).group(1)
    named = set(re.findall(r"\*(Create & send[^*]*)\*", README))
    if not named:
        pytest.skip("the docs no longer name the send button")
    assert named == {label}


def _documented_invoice_examples() -> list[str]:
    html = _read("web/index.html")
    placeholder = re.search(r"id=\"command-input\"[^>]*?placeholder='([^']+)'", html).group(1)
    return re.findall(r"`(Invoice [^`]+)`", README) + re.findall(r'"(Invoice [^"]+)"', placeholder)


@pytest.mark.parametrize("text", _documented_invoice_examples())
def test_documented_invoice_examples_send_as_typed(client, text):
    # README "What it does" and the dashboard command bar both offer these sentences.
    routed = client.post("/api/command", json={"text": text}).json()
    assert routed["intent"] == "create_invoice"
    x = routed["extract"]
    assert x["missing_fields"] == []
    draft = {key: x[key] for key in ("client_name", "client_email", "currency", "items")}
    draft["term_days"] = x["due_days"]
    created = client.post("/api/invoices", json={"draft": draft, "send": True})
    assert created.status_code == 201
    assert created.json()["status"] == "SENT"


def test_readme_template_count_matches_the_fallback_pack():
    counts = {int(n) for n in re.findall(r"(\d+) reminder templates", README)}
    if not counts:
        pytest.skip("the README no longer counts the reminder templates")
    assert counts == {len(fallback.TEMPLATES)}


def test_readme_says_how_to_move_off_a_busy_port():
    assert "BILLHOUND_PORT" in README


# -------------------------------------------------------------- the demo --
def test_demo_matches_acmes_payment_history(client):
    said = re.search(r"usually pays (?:about |around |roughly |~)?(\w+) days late", README)
    if not said:
        pytest.skip("the demo no longer quotes Acme's lateness")
    word = said.group(1).lower()
    assert word.isdigit() or word in NUMBER_WORDS, f"cannot read {word!r} as a number"
    days = int(word) if word.isdigit() else NUMBER_WORDS.index(word)
    clients = client.get("/api/clients").json()["clients"]
    acme = next(c for c in clients if c["name"] == "Acme Studios")
    assert days == round(acme["avg_days_late"])


# ----------------------------------------------------------------- reminder policy --
def test_a_reminder_paypal_rejects_stays_pending(client, monkeypatch):
    # reminder policy: the 2-reminders/day cap is handled; a cap hit stays pending.
    drafted = {item["reminder"]["id"] for item in _queue(client)}

    def capped(*_args, **_kwargs):
        raise PayPalError("reminder limit reached", name="UNPROCESSABLE_ENTITY", status_code=422)

    monkeypatch.setattr(client.app.state.billhound.gateway, "remind", capped)
    assert not client.post(f"/api/chase/{min(drafted)}/approve").is_success
    client.post("/api/settings", json={"autopilot": True})
    run = client.post("/api/chase/run").json()
    assert run["sent"] == 0 and run["errors"]
    pending = {i["reminder"]["id"] for i in _queue(client) if i["reminder"]["status"] == "pending"}
    assert pending == drafted
