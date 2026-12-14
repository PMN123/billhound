"""The canonical demo, held to the seed (src/billhound/paypal/seed.py).

The recorded video and the README speed-run take one path: approve Acme's
gentle nudge, jump +7 days, run autopilot, let Acme pay, open Clients. These
tests pin what that path shows, so a seed edit cannot quietly break the story:

- day 0: three overdue invoices, one per stage;
- +7 days: all three stages at once, one client each (Juniper gentle, Acme
  firm, Nimbus final), and autopilot sends exactly the gentle and firm ones;
- Nimbus Labs is the D (40) to watch at every step;
- four personalities: Maple pays early, Acme ~10 days late, Nimbus very late,
  Juniper has no history yet;
- no third-party brand in the book or the UI's sample text.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings
from billhound.core.clock import Clock
from billhound.paypal.mock import MockPayPal
from billhound.paypal.seed import seed_demo_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(tmp_path):
    settings = load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db")})
    with TestClient(create_app(settings)) as c:
        yield c


def _queue(client) -> list[dict]:
    return client.get("/api/chase/queue").json()["queue"]


def _grades(client) -> dict[str, tuple[str, int]]:
    return {c["name"]: (c["grade"], c["score"]) for c in client.get("/api/clients").json()["clients"]}


def _stages(queue) -> dict[str, tuple[str, str, int]]:
    return {
        i["invoice"]["number"]: (i["stage"], i["invoice"]["client_name"], i["invoice"]["days_overdue"])
        for i in queue
    }


def _assert_nimbus_is_the_one_to_watch(client) -> None:
    grades = _grades(client)
    assert grades["Nimbus Labs"] == ("D", 40)
    assert min(grades.values(), key=lambda g: g[1]) == ("D", 40)


def test_day_zero_has_one_overdue_invoice_per_stage(client):
    stats = client.get("/api/stats").json()
    assert (stats["overdue_count"], stats["overdue_amount"], stats["outstanding"]) == (3, "2950.00", "4270.00")
    assert _stages(_queue(client)) == {
        "1009": ("final", "Nimbus Labs", 48),
        "1008": ("firm", "Nimbus Labs", 25),
        "1006": ("gentle", "Acme Studios", 10),
    }
    juniper = next(i for i in client.get("/api/invoices").json()["invoices"] if i["number"] == "1010")
    assert (juniper["status"], juniper["days_overdue"]) == ("SENT", 0)  # due in three days
    assert _grades(client) == {
        "Nimbus Labs": ("D", 40), "Acme Studios": ("D", 53), "Juniper Design": ("B", 75), "Maple & Co": ("A", 100),
    }


def test_the_recorded_path_shows_all_three_stages_and_nimbus_stays_the_d_to_watch(client):
    _assert_nimbus_is_the_one_to_watch(client)
    acme = next(i for i in _queue(client) if i["invoice"]["number"] == "1006")
    assert client.post(f"/api/chase/{acme['reminder']['id']}/approve", json={}).status_code == 200
    _assert_nimbus_is_the_one_to_watch(client)

    client.post("/api/demo/advance", json={"days": 7})
    queue = _queue(client)
    assert _stages(queue) == {
        "1009": ("final", "Nimbus Labs", 55),
        "1008": ("final", "Nimbus Labs", 32),
        "1006": ("firm", "Acme Studios", 17),
        "1010": ("gentle", "Juniper Design", 4),
    }
    assert [i["stage"] for i in queue] == ["final", "final", "firm", "gentle"]  # most urgent first
    _assert_nimbus_is_the_one_to_watch(client)

    client.post("/api/settings", json={"autopilot": True})
    run = client.post("/api/chase/run").json()
    assert (run["sent"], run["skipped_final"], run["errors"]) == (2, 2, [])
    sent = {
        e["invoice_number"] for e in client.get("/api/activity").json()["events"]
        if e["kind"] == "reminder.sent" and e["actor"] == "autopilot"
    }
    assert sent == {"1006", "1010"}  # the gentle and the firm; both finals wait for a human
    assert {i["invoice"]["number"] for i in _queue(client)} == {"1008", "1009"}
    _assert_nimbus_is_the_one_to_watch(client)

    client.post("/api/demo/simulate", json={"invoice_id": "MOCK-1006", "action": "pay"})
    _assert_nimbus_is_the_one_to_watch(client)


def test_four_payment_personalities(client):
    clients = {c["name"]: c for c in client.get("/api/clients").json()["clients"]}
    assert clients["Maple & Co"]["late_ratio"] == 0 and clients["Maple & Co"]["grade"] == "A"  # pays early
    assert round(clients["Acme Studios"]["avg_days_late"]) == 10  # habitually ~10 days late
    assert clients["Nimbus Labs"]["avg_days_late"] >= 20  # the problem child
    assert clients["Juniper Design"]["paid_count"] == 0  # brand new: no history yet


# ------------------------------------------------------- trademark hygiene --
#: Product and company names that must never appear in demo data (the first
#: one did, until this check). Generic words (Acme, Maple, Nimbus, Juniper,
#: Birch) are fine; real brands are not.
BRANDS = (
    "webflow", "figma", "slack", "shopify", "stripe", "notion", "google", "gmail", "apple",
    "amazon", "microsoft", "adobe", "photoshop", "wordpress", "squarespace", "wix", "zoom",
    "dropbox", "canva", "hubspot", "salesforce", "quickbooks", "xero", "freshbooks",
    "mailchimp", "upwork", "fiverr", "etsy", "instagram", "facebook", "linkedin", "tiktok",
    "youtube", "netflix", "spotify", "github", "jira", "trello", "asana", "airtable", "venmo",
)
_BRAND_RE = re.compile(r"\b(" + "|".join(BRANDS) + r")\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")


def _seeded_book(tmp_path):
    gw = MockPayPal(tmp_path / "seed.db", Clock())
    seed_demo_data(gw, Clock())
    return gw.list_invoices()


def test_the_demo_book_names_no_real_brand_or_mailbox(tmp_path):
    book = _seeded_book(tmp_path)
    assert len(book) == 10
    for inv in book:
        text = " ".join([inv.client_name, inv.client_email, inv.note, *(i.name for i in inv.items)])
        assert not _BRAND_RE.search(text), (inv.number, text)
        assert inv.client_email.endswith(".test")  # RFC 2606: reserved, never a real mailbox
    assert next(i for i in book if i.number == "1006").items[0].name == "Website migration"


def _ui_samples() -> str:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    placeholders = re.findall(r"placeholder=(?:'([^']*)'|\"([^\"]*)\")", html)
    hints = re.search(r"const HINTS = \[(.*?)\];", js, re.S).group(1)
    hostile = re.search(r"const HOSTILE_SAMPLE = (\".*?\");", js).group(1)
    test_ai = re.search(r"Invoice Maple & Co [^\"]+", js).group(0)
    return "\n".join(["".join(p) for p in placeholders] + [hints, hostile, test_ai])


def test_the_ui_samples_name_no_real_brand_or_mailbox():
    samples = _ui_samples()
    assert "website migration" in samples
    assert not _BRAND_RE.search(samples), _BRAND_RE.search(samples)
    domains = _EMAIL_RE.findall(samples)
    assert domains and all(d.endswith(".test") for d in domains), domains


@pytest.mark.parametrize(
    "text, item",
    [
        # The New invoice chip: an acronym stays an acronym.
        ("Nimbus Labs: 12 hours of API consulting at $95/hr, due end of month, ap@nimbuslabs.test",
         "API consulting"),
        # The command-bar example and Settings' test sentence: no leading article.
        ("Invoice Acme Studios $800 for the website migration, net 14, billing@acmestudios.test",
         "Website migration"),
        ("Invoice Maple & Co $600 for the monthly design retainer, net 30, accounts@mapleco.test",
         "Monthly design retainer"),
        ("Logo design for Acme Studios — $800, net 14, billing@acmestudios.test", "Logo design"),
        ("Invoice Acme Studios $800 for an onboarding workshop, net 14, billing@acmestudios.test",
         "Onboarding workshop"),
    ],
)
def test_sample_sentences_draft_line_items_as_an_invoice_would_name_them(text, item):
    from datetime import date

    from billhound.ai import fallback

    assert [i.name for i in fallback.extract(text, date(2026, 11, 4)).items] == [item]


# ------------------------------------------------- the grade, explained --
def _breakdowns(client) -> dict[str, dict]:
    return {c["name"]: c for c in client.get("/api/clients").json()["clients"]}


def test_nimbus_labs_forty_is_the_sum_of_four_penalties(client):
    nimbus = _breakdowns(client)["Nimbus Labs"]
    b = nimbus["breakdown"]
    # Starts at 100; 2.5 x 25 days late capped at 40; 30 x 1 late / (1 + 2);
    # 20 x $2,150 overdue / $4,250 billed; no reminders yet.
    assert b == {
        "base": 100, "lateness": 40.0, "late_ratio": 10.0, "exposure": 10.1, "reminders": 0.0,
        "late_count": 1, "ratio_sample": 1, "overdue_outstanding": "2150.00", "total_billed": "4250.00",
        "reminders_sent": 0,
    }
    assert (nimbus["score"], nimbus["grade"]) == (40, "D")


def test_every_breakdown_adds_up_to_its_score(client):
    acme = next(i for i in _queue(client) if i["invoice"]["number"] == "1006")
    client.post(f"/api/chase/{acme['reminder']['id']}/approve", json={})
    client.post("/api/demo/advance", json={"days": 7})
    client.post("/api/settings", json={"autopilot": True})
    client.get("/api/chase/queue")
    client.post("/api/chase/run")
    for name, c in _breakdowns(client).items():
        b = c["breakdown"]
        total = b["base"] - b["lateness"] - b["late_ratio"] - b["exposure"] - b["reminders"]
        # Each term is rounded to 0.1 for display; the score rounds their exact sum.
        assert abs(total - c["score"]) <= 0.7, (name, b, c["score"])
    juniper = _breakdowns(client)["Juniper Design"]
    # A newcomer starts at 75: one overdue invoice (all of its billing) and one nudge.
    assert juniper["breakdown"]["base"] == 75
    assert (juniper["breakdown"]["exposure"], juniper["breakdown"]["reminders"]) == (20.0, 2.0)
    assert (juniper["score"], juniper["grade"]) == (53, "D")


def test_the_brief_is_written_without_the_grades_working(client, monkeypatch):
    from billhound.ai import prompts

    seen = {}
    real = prompts.build_brief_prompt

    def spy(stats, clients):
        seen["clients"] = clients
        return real(stats, clients)

    monkeypatch.setattr(prompts, "build_brief_prompt", spy)

    class Echo:  # answers nothing usable, so the template writes the brief
        name, model = "anthropic", "test"

        def complete(self, system, user, *, max_tokens=1200):
            return "{}"

        def health(self):
            return {"ok": True, "last_ok_at": None, "last_error": None}

    client.app.state.billhound.provider = Echo()
    client.get("/api/brief", params={"force": "true"})
    assert seen["clients"] and all("breakdown" not in c for c in seen["clients"])
