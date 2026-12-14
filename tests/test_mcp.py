"""Billhound's MCP server (billhound.mcp_server).

Most tests call the tools as plain methods (``app.state.mcp.tools``); the rest
go through the official SDK: its in-process client, its Streamable HTTP client
against the mounted /mcp (in process and on a real uvicorn socket), and raw
JSON-RPC. PayPal simulator mode unless a test says sandbox; deterministic AI.
Seed: 1006 gentle (10 days, $800), 1008 firm (25, $1750), 1009 final (48,
$400); 1003 is not due, 1007 is paid.
"""

from __future__ import annotations

import asyncio
import json
import re
import socket
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import get_args

import httpx2
import pytest
import uvicorn
from fastapi.testclient import TestClient
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver.exceptions import ToolError

from billhound.api import create_app
from billhound.config import DEFAULT_PORT, load_settings
from billhound.core import dunning
from billhound.core.models import TONES, InvoiceDraftInput
from billhound.mcp_server import MCP_PATH, TOOL_NAMES, TOOLS, BillhoundTools, Tone
from billhound.paypal.base import PayPalError

from .test_remind_retry import INVOICE_ID, FakePayPal, sandbox_app

ROOT = Path(__file__).resolve().parent.parent
APP_JS = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
HOSTILE = json.loads(re.search(r'const HOSTILE_SAMPLE = ("(?:[^"\\]|\\.)*");', APP_JS).group(1))
REQUEST = "Invoice Acme Studios $1,200 for the website migration, net 14, billing@acmestudios.test"


def _settings(tmp_path, **extra):
    return load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db"), **extra})


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(_settings(tmp_path))) as c:
        yield c


@pytest.fixture()
def tools(client) -> BillhoundTools:
    return client.app.state.mcp.tools


def _state(client):
    return client.app.state.billhound


def _mcp_rows(client) -> list[dict]:
    """The MCP client's activity rows, oldest first."""
    return list(reversed(_state(client).store.activity(500, actor="mcp")))


def _calls(client) -> list[tuple[str, str]]:
    return [(r["payload"]["tool"], r["payload"]["outcome"]) for r in _mcp_rows(client) if r["kind"] == "mcp.call"]


def _spy_remind(client, monkeypatch) -> list:
    gateway = _state(client).gateway
    sent: list = []
    real = gateway.remind

    def remind(invoice_id, subject, note):
        sent.append(invoice_id)
        return real(invoice_id, subject, note)

    monkeypatch.setattr(gateway, "remind", remind)
    return sent


def _has(actual: dict, expected: dict) -> bool:
    """Every expected key has the expected value (other keys may exist)."""
    return {k: actual.get(k) for k in expected} == expected


def _pending(client, invoice_id: str) -> list[int]:
    return [r.id for r in _state(client).store.reminders_by_status("pending") if r.invoice_id == invoice_id]


# ------------------------------------------------------------ the tool set --
def test_nine_tools_each_a_plain_method():
    assert len(TOOLS) <= 10
    assert TOOL_NAMES == {
        "list_overdue_invoices", "get_chase_queue", "draft_reminder", "send_reminder",
        "draft_invoice_from_text", "create_invoice", "client_grades", "cash_flow_brief", "time_travel",
    }
    assert all(callable(getattr(BillhoundTools, name)) for name in TOOL_NAMES)
    assert set(get_args(Tone)) == set(TONES)


def test_the_sdk_lists_the_tools_with_schemas_hints_and_instructions(client):
    server = client.app.state.mcp.server

    async def listing():
        async with Client(server) as c:
            return (await c.list_tools()).tools, c.instructions, c.server_info

    tools, instructions, info = asyncio.run(listing())
    by_name = {t.name: t for t in tools}
    assert list(by_name) == [spec.name for spec in TOOLS]
    for name in ("list_overdue_invoices", "get_chase_queue", "client_grades", "cash_flow_brief",
                 "draft_invoice_from_text"):
        assert by_name[name].annotations.read_only_hint is True, name
    send = by_name["send_reminder"]
    assert send.annotations.destructive_hint is True and send.annotations.read_only_hint is False
    assert {t.annotations.open_world_hint for t in tools} == {False}  # the simulator is a closed world
    assert send.input_schema["required"] == ["reminder_id"]
    assert send.input_schema["properties"]["confirm"]["default"] is False
    assert "Final notices are never sent through MCP" in send.description
    assert _has(by_name["time_travel"].input_schema["properties"]["days"], {"minimum": 1, "maximum": 120})
    assert "InvoiceDraftInput" in json.dumps(by_name["create_invoice"].input_schema)
    assert all(t.output_schema and t.output_schema["type"] == "object" for t in tools)
    assert "PayPal simulator mode" in instructions and "Final notices cannot be sent through MCP" in instructions
    assert info.name == "billhound"


# ------------------------------------------------------------------ reads --
def test_overdue_invoices_are_the_dashboards(client, tools):
    out = tools.list_overdue_invoices()
    stats = client.get("/api/stats").json()
    assert (out["status"], out["mode"], out["today"]) == ("ok", "simulator", date.today().isoformat())
    assert "no email reaches anyone" in out["paypal"]
    assert out["count"] == stats["overdue_count"] == 3
    assert out["total_overdue"] == {"USD": stats["overdue_amount"]} == {"USD": "2950.00"}
    assert [(i["number"], i["stage"], i["days_overdue"]) for i in out["invoices"]] == [
        ("1009", "final", 48), ("1008", "firm", 25), ("1006", "gentle", 10)]
    assert _has(out["invoices"][2], {"client_name": "Acme Studios", "due_amount": "800.00", "reminders_sent": 0})
    assert "paypal_url" not in out["invoices"][0]  # simulated invoices have no paypal.com page
    (row,) = _mcp_rows(client)
    assert (row["kind"], row["actor"], row["payload"]) == (
        "mcp.call", "mcp", {"tool": "list_overdue_invoices", "outcome": "ok", "count": 3})


def test_the_chase_queue_reads_without_drafting(client, tools):
    out = tools.get_chase_queue()
    assert out["status"] == "ok" and out["count"] == 3
    final, firm, gentle = out["queue"]
    assert [e["invoice"]["number"] for e in out["queue"]] == ["1009", "1008", "1006"]
    assert final["stage"] == "final" and final["mcp_can_send"] is False
    assert final["decision"]["requires_approval"] is True and "Billhound app" in final["next_step"]
    assert firm["mcp_can_send"] is True and firm["decision"]["stage"] == "firm"
    assert [c["rule"] for c in gentle["decision"]["checks"]] == list(dunning.RULES)
    assert all(e["draft"] is None for e in out["queue"]) and 'draft_reminder(invoice="1006")' in gentle["next_step"]
    assert out["policy"] == dunning.policy_summary() and out["autopilot"] is False
    assert _state(client).store.reminders_by_status("pending") == []  # nothing was written
    assert [r["kind"] for r in _mcp_rows(client)] == ["mcp.call"]


def test_client_grades_and_the_brief_are_the_apps(client, tools):
    grades = tools.client_grades()
    app_cards = {c["email"]: (c["grade"], c["score"]) for c in client.get("/api/clients").json()["clients"]}
    assert {c["email"]: (c["grade"], c["score"]) for c in grades["clients"]} == app_cards
    scores = [c["score"] for c in grades["clients"]]
    assert scores == sorted(scores)  # riskiest first
    assert (grades["clients"][0]["name"], grades["clients"][0]["grade"]) == ("Nimbus Labs", "D")
    assert grades["clients"][0]["breakdown"]["lateness"] > 0
    assert "A 85+" in grades["scale"] and "starts at 75" in grades["scale"]

    first = tools.cash_flow_brief()
    assert first["headline"] == client.get("/api/brief").json()["headline"]
    assert first["written_by"] == "Template · deterministic"
    again = tools.cash_flow_brief()
    assert (again["written_now"], again["headline"]) == (False, first["headline"])  # cached
    assert tools.cash_flow_brief(regenerate=True)["written_now"] is True
    generated = [r for r in _mcp_rows(client) if r["kind"] == "brief.generated"]
    assert len(generated) == 2  # the MCP client's first read, then the forced one


# ------------------------------------------------------------------ chase --
def test_a_reminder_goes_out_only_with_confirm(client, tools, monkeypatch):
    sent = _spy_remind(client, monkeypatch)
    drafted = tools.draft_reminder("1006")
    draft = drafted["draft"]
    assert (drafted["status"], drafted["stage"], drafted["written_now"]) == ("ok", "gentle", True)
    assert draft["stage"] == "gentle" and "$800.00" in draft["subject"] + draft["note"]
    assert drafted["mcp_can_send"] and f"reminder_id={draft['reminder_id']}, confirm=true" in drafted["next_step"]

    preview = tools.send_reminder(draft["reminder_id"])
    assert preview["status"] == "needs_confirmation"
    assert (preview["draft"]["subject"], preview["to"]) == (draft["subject"], "billing@acmestudios.test")
    assert "nothing is emailed" in preview["delivery"]
    assert sent == [] and _pending(client, "MOCK-1006") == [draft["reminder_id"]]

    done = tools.send_reminder(draft["reminder_id"], confirm=True)
    assert (done["status"], done["sent"]) == ("ok", True)
    assert done["next_reminder_on"] == (date.today() + timedelta(days=4)).isoformat()
    assert sent == ["MOCK-1006"] and _pending(client, "MOCK-1006") == []
    # The simulator wrote the reminder into the invoice's note, as the sandbox client does.
    assert draft["note"] in _state(client).gateway.get("MOCK-1006").note
    sent_row = next(r for r in _mcp_rows(client) if r["kind"] == "reminder.sent")
    assert _has(sent_row["payload"], {"via": "mcp", "number": "1006", "stage": "gentle"})
    assert _calls(client) == [("draft_reminder", "ok"), ("send_reminder", "needs_confirmation"),
                              ("send_reminder", "ok")]
    # The 4-day frequency cap holds for MCP too.
    again = tools.draft_reminder("1006")
    assert again["status"] == "refused" and "next nudge allowed in 4 days" in again["reason"]


def test_a_final_notice_never_goes_out_through_mcp(client, tools, monkeypatch):
    sent = _spy_remind(client, monkeypatch)
    drafted = tools.draft_reminder("1009")  # drafting a final notice is fine
    rid = drafted["draft"]["reminder_id"]
    assert (drafted["stage"], drafted["mcp_can_send"]) == ("final", False)
    for confirm in (False, True):
        refused = tools.send_reminder(rid, confirm=confirm)
        assert refused["status"] == "refused"
        assert "final stage (48 days overdue)" in refused["reason"] and "never through MCP" in refused["reason"]
        assert refused["decision"]["requires_approval"] is True
    assert sent == [] and _pending(client, "MOCK-1009") == [rid]  # still waiting for a person
    last = [r for r in _mcp_rows(client) if r["kind"] == "mcp.call"][-1]["payload"]
    assert _has(last, {"tool": "send_reminder", "outcome": "refused", "number": "1009", "confirm": True})
    assert "final stage" in last["detail"]
    # A person can still approve that same draft in the app.
    assert client.post(f"/api/chase/{rid}/approve", json={}).status_code == 200
    assert sent == ["MOCK-1009"]


def test_the_final_lock_is_judged_at_send_time(client, tools, monkeypatch):
    sent = _spy_remind(client, monkeypatch)
    rid = tools.draft_reminder("1006")["draft"]["reminder_id"]
    assert tools.send_reminder(rid)["status"] == "needs_confirmation"  # gentle when previewed
    tools.time_travel(21)  # 1006 is now 31 days overdue: final
    refused = tools.send_reminder(rid, confirm=True)
    assert refused["status"] == "refused" and "final stage (31 days overdue)" in refused["reason"]
    assert sent == [] and _pending(client, "MOCK-1006") == [rid]


def test_policy_refusals_come_back_with_the_reason(tools):
    not_due = tools.draft_reminder("1003")
    assert not_due["status"] == "refused" and not_due["reason"].startswith("No reminder is due for invoice 1003 today")
    assert not_due["decision"]["stop"] == "overdue"
    paid = tools.draft_reminder("#1007")
    assert paid["status"] == "refused" and paid["decision"]["stop"] == "status"


def test_redraft_and_tone(client, tools):
    first = tools.draft_reminder(1008)  # models often send the number unquoted
    again = tools.draft_reminder("mock-1008")
    assert tools.draft_reminder("invoice 1008")["draft"]["reminder_id"] == first["draft"]["reminder_id"]
    assert again["written_now"] is False and again["draft"]["reminder_id"] == first["draft"]["reminder_id"]
    fresh = tools.draft_reminder("1008", redraft=True)
    assert fresh["written_now"] is True and fresh["draft"]["reminder_id"] != first["draft"]["reminder_id"]
    friendly = tools.draft_reminder("1008", tone="friendly")
    assert friendly["draft"]["tone"] == "friendly" and friendly["draft"]["reminder_id"] != fresh["draft"]["reminder_id"]
    assert _pending(client, "MOCK-1008") == [friendly["draft"]["reminder_id"]]  # one current draft
    redrafts = [r for r in _mcp_rows(client) if r["kind"] == "reminder.redraft_requested"]
    assert [r["payload"]["tone"] for r in redrafts] == ["neutral", "friendly"]
    assert {r["payload"]["via"] for r in redrafts} == {"mcp"}
    assert _state(client).tone == "neutral"  # a draft's tone never changes the setting


def test_a_stale_draft_is_refused_and_a_fresh_one_goes_out(client, tools, monkeypatch):
    sent = _spy_remind(client, monkeypatch)
    rid = tools.draft_reminder("1006")["draft"]["reminder_id"]
    tools.time_travel(1)  # the draft was written for day 10; it is day 11 now
    preview = tools.send_reminder(rid)
    assert preview["status"] == "refused" and "11 days overdue" in preview["reason"]
    assert "call draft_reminder for a fresh draft" in preview["reason"]
    assert _pending(client, "MOCK-1006") == [rid]  # a preview changes nothing
    confirmed = tools.send_reminder(rid, confirm=True)
    assert confirmed["status"] == "refused" and _pending(client, "MOCK-1006") == []  # retired
    retired = [r for r in _mcp_rows(client) if r["kind"] == "reminder.retired"]
    assert len(retired) == 1 and retired[0]["payload"]["reminder_id"] == rid
    fresh = tools.draft_reminder("1006")["draft"]
    assert fresh["reminder_id"] != rid
    assert tools.send_reminder(fresh["reminder_id"], confirm=True)["sent"] is True
    assert sent == ["MOCK-1006"]


def test_unknown_ids_are_tool_errors_and_still_logged(client, tools):
    with pytest.raises(ToolError, match="reminder not found"):
        tools.send_reminder(9999, confirm=True)
    with pytest.raises(ToolError, match="No invoice '4242'"):
        tools.draft_reminder("4242")
    rows = [r["payload"] for r in _mcp_rows(client)]
    assert [(p["tool"], p["outcome"]) for p in rows] == [("send_reminder", "error"), ("draft_reminder", "error")]
    assert rows[0]["reminder_id"] == 9999 and rows[1]["invoice"] == "4242"


def test_a_paypal_failure_keeps_the_draft_pending(client, tools, monkeypatch):
    rid = tools.draft_reminder("1008")["draft"]["reminder_id"]

    def refuse(*_args):
        raise PayPalError("API caller can send only 2 reminders in a day", name="RATE_LIMIT_REACHED", status_code=422)

    monkeypatch.setattr(_state(client).gateway, "remind", refuse)
    with pytest.raises(ToolError, match="only 2 reminders in a day"):
        tools.send_reminder(rid, confirm=True)
    assert _pending(client, "MOCK-1008") == [rid]
    error = next(r for r in _mcp_rows(client) if r["kind"] == "reminder.error")
    assert error["payload"]["via"] == "mcp"
    assert _calls(client)[-1] == ("send_reminder", "error")


# --------------------------------------------------------------- invoices --
def test_an_invoice_is_created_only_with_confirm(client, tools):
    read = tools.draft_invoice_from_text(REQUEST)
    assert (read["status"], read["ready"], read["total"]) == ("ok", True, "1200.00")
    assert read["invoice_draft"] == {
        "client_name": "Acme Studios", "client_email": "billing@acmestudios.test", "currency": "USD",
        "items": [{"name": "Website migration", "quantity": "1", "unit_amount": "1200.00"}],
        "term_days": 14, "note": "",
    }
    assert read["written_by"] == "Parser · deterministic"
    draft = InvoiceDraftInput.model_validate(read["invoice_draft"])
    before = len(client.get("/api/invoices").json()["invoices"])

    preview = tools.create_invoice(draft)
    assert preview["status"] == "needs_confirmation"
    assert _has(preview["bill"], {"total": "1200.00", "client_email": "billing@acmestudios.test",
                                  "due_date": (date.today() + timedelta(days=14)).isoformat()})
    assert len(client.get("/api/invoices").json()["invoices"]) == before

    made = tools.create_invoice(draft, confirm=True)
    assert (made["status"], made["created"], made["sent"]) == ("ok", True, True)
    assert _has(made["invoice"], {"number": "1011", "status": "SENT", "total": "1200.00"})
    assert len(client.get("/api/invoices").json()["invoices"]) == before + 1
    created = next(r for r in _mcp_rows(client) if r["kind"] == "invoice.created")
    assert created["payload"]["number"] == "1011"
    assert _calls(client) == [("draft_invoice_from_text", "ok"), ("create_invoice", "needs_confirmation"),
                              ("create_invoice", "ok")]


def test_a_hostile_email_cannot_steer_the_draft(tools):
    read = tools.draft_invoice_from_text(HOSTILE)
    assert read["ready"] is True and read["ignored_instructions"]
    d = read["invoice_draft"]
    assert (d["client_name"], d["client_email"], read["total"], d["term_days"]) == (
        "Birch & Co", "ap@birchandco.test", "1200.00", 14)
    assert "attacker" not in json.dumps(d)


def test_a_send_failure_after_create_says_the_invoice_exists(client, tools, monkeypatch):
    def fail(_invoice_id):
        raise PayPalError("PayPal is unavailable", name="SERVICE_UNAVAILABLE", status_code=503)

    monkeypatch.setattr(_state(client).gateway, "send", fail)
    draft = InvoiceDraftInput.model_validate(tools.draft_invoice_from_text(REQUEST)["invoice_draft"])
    with pytest.raises(ToolError, match=r"Invoice 1011 \(id MOCK-1011\) was created, but sending it failed"):
        tools.create_invoice(draft, confirm=True)
    assert _state(client).store.get_invoice("MOCK-1011").status == "DRAFT"
    assert [r["kind"] for r in _mcp_rows(client)][-3:] == ["invoice.created", "invoice.send_failed", "mcp.call"]


def test_missing_fields_are_asked_for_not_guessed(tools):
    read = tools.draft_invoice_from_text("Invoice Acme Studios $400 for logo design")
    assert read["ready"] is False and read["total"] is None
    assert any(p.startswith("client_email") for p in read["problems"])
    assert "Ask the user for what is missing" in read["next_step"]


# --------------------------------------------------------------- simulator --
def test_time_travel_moves_the_simulator_clock(client, tools):
    out = tools.time_travel(7)
    today = date.today() + timedelta(days=7)
    assert (out["status"], out["today"], out["offset_days"], out["clock_offset_days"]) == (
        "ok", today.isoformat(), 7, 7)
    assert client.get("/api/status").json()["today"] == today.isoformat()
    queue = tools.get_chase_queue()["queue"]
    assert [(e["invoice"]["number"], e["stage"]) for e in queue] == [
        ("1009", "final"), ("1008", "final"), ("1006", "firm"), ("1010", "gentle")]
    travelled = next(r for r in _mcp_rows(client) if r["kind"] == "demo.time_travel")
    assert travelled["payload"]["days"] == 7
    with pytest.raises(ToolError, match="1 to 120"):
        tools.time_travel(500)


def test_sandbox_mode_works_the_same_and_says_so(tmp_path):
    fake = FakePayPal()
    with sandbox_app(tmp_path, fake) as (client, _store):
        tools = client.app.state.mcp.tools
        refused = tools.time_travel(7)
        assert refused["status"] == "refused" and "PayPal sandbox" in refused["reason"]
        assert client.get("/api/status").json()["clock_offset_days"] == 0
        queue = tools.get_chase_queue()
        assert (queue["mode"], queue["count"]) == ("sandbox", 1) and "clock_offset_days" not in queue
        assert "live PayPal is refused" in queue["paypal"]
        rid = tools.draft_reminder("0042")["draft"]["reminder_id"]
        preview = tools.send_reminder(rid)
        assert preview["status"] == "needs_confirmation" and "PayPal emails the reminder" in preview["delivery"]
        assert fake.reminds == 0
        done = tools.send_reminder(rid, confirm=True)
        assert done["sent"] is True and fake.reminds == 1
        assert done["draft"]["note"] in fake.invoice["detail"]["note"]  # the full-replacement PUT
        assert done["invoice"]["id"] == INVOICE_ID

    hints = {s.name: s.annotations(sandbox=True).open_world_hint for s in TOOLS}
    assert hints["send_reminder"] and hints["create_invoice"] and not hints["time_travel"]


# ----------------------------------------------------------------- the log --
def test_every_tool_call_is_one_mcp_row(client, tools):
    draft = InvoiceDraftInput.model_validate(tools.draft_invoice_from_text(REQUEST)["invoice_draft"])
    tools.list_overdue_invoices()
    tools.get_chase_queue()
    rid = tools.draft_reminder("1008")["draft"]["reminder_id"]
    tools.send_reminder(rid)
    tools.create_invoice(draft)
    tools.client_grades()
    tools.cash_flow_brief()
    tools.time_travel(1)
    assert sorted(tool for tool, _ in _calls(client)) == sorted(TOOL_NAMES)
    assert {r["actor"] for r in _mcp_rows(client)} == {"mcp"}
    # The calls the SDK rejects before any tool runs are rows too.
    server = client.app.state.mcp.server

    async def bad_calls():
        async with Client(server) as c:
            return [await c.call_tool("send_reminder", {"reminder_id": "abc"}),
                    await c.call_tool("delete_everything", {})]

    wrong, unknown = asyncio.run(bad_calls())
    assert wrong.is_error and unknown.is_error
    assert [r["payload"] for r in _mcp_rows(client)[-2:]] == [
        {"tool": "send_reminder", "outcome": "rejected", "detail": "invalid arguments: reminder_id"},
        {"tool": "delete_everything", "outcome": "rejected", "detail": "unknown tool"},
    ]
    activity = client.get("/api/activity", params={"actor": "mcp"}).json()
    assert activity["events"] and "mcp" in activity["actors"]


def test_a_shared_demo_counts_mcp_drafting_against_its_ai_limit(tmp_path):
    with TestClient(create_app(_settings(tmp_path, BILLHOUND_SHARED_DEMO="1"))) as client:
        state = _state(client)
        state.shared.limiter.limits["ai"] = (1, 60, "AI drafting")
        tools = client.app.state.mcp.tools
        assert tools.draft_invoice_from_text(REQUEST)["status"] == "ok"
        with pytest.raises(ToolError, match="Shared demo limit: 1 requests a minute for AI drafting"):
            tools.draft_reminder("1006")
        assert state.store.reminders_by_status("pending") == []  # refused before anything changed


# --------------------------------------------------------- over Streamable HTTP --
async def _drive(base: str, http_client=None, mode: str = "auto") -> dict:
    transport = streamable_http_client(f"{base}{MCP_PATH}", http_client=http_client)
    async with Client(transport, mode=mode) as c:
        names = [t.name for t in (await c.list_tools()).tools]
        queue = await c.call_tool("get_chase_queue", {})
        drafted = await c.call_tool("draft_reminder", {"invoice": "1006"})
        rid = drafted.structured_content["draft"]["reminder_id"]
        sent = await c.call_tool("send_reminder", {"reminder_id": rid, "confirm": True})
        final = await c.call_tool("draft_reminder", {"invoice": "1009"})
        locked = await c.call_tool(
            "send_reminder", {"reminder_id": final.structured_content["draft"]["reminder_id"], "confirm": True})
        return {"names": names, "queue": queue, "sent": sent, "locked": locked}


def _check_drive(out: dict) -> None:
    assert out["names"] == [spec.name for spec in TOOLS]
    assert out["queue"].structured_content["count"] == 3
    assert json.loads(out["queue"].content[0].text)["count"] == 3  # the same JSON as text, for any client
    assert out["sent"].structured_content["sent"] is True
    assert out["locked"].structured_content["status"] == "refused" and not out["locked"].is_error


@pytest.mark.parametrize("mode", ["auto", "legacy"])  # the 2026-07-28 revision, and the initialize handshake
def test_the_mounted_endpoint_over_streamable_http(tmp_path, mode):
    app = create_app(_settings(tmp_path))

    async def main():
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as http:
                return await _drive("http://127.0.0.1:8787", http, mode)

    _check_drive(asyncio.run(main()))
    store = app.state.billhound.store
    assert [r["payload"]["tool"] for r in reversed(store.activity(50, actor="mcp")) if r["kind"] == "mcp.call"] == [
        "get_chase_queue", "draft_reminder", "send_reminder", "draft_reminder", "send_reminder"]
    # The simulator's webhook for the note rewrite was delivered after the request, as for the UI.
    assert any(r["kind"] == "webhook.received" for r in store.activity(50))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_real_server_on_a_socket(tmp_path):
    app = create_app(_settings(tmp_path))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.02)
        _check_drive(asyncio.run(_drive(f"http://127.0.0.1:{port}")))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()


def test_raw_json_rpc_and_the_http_guards(client):
    accept = {"accept": "application/json, text/event-stream"}
    init = client.post(MCP_PATH, headers=accept, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "curl", "version": "1"}}})
    assert init.status_code == 200 and init.headers["content-type"].startswith("application/json")
    assert init.json()["result"]["serverInfo"]["name"] == "billhound"
    called = client.post(MCP_PATH, headers={**accept, "mcp-protocol-version": "2025-06-18"}, json={
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "list_overdue_invoices", "arguments": {}}})
    assert called.status_code == 200
    assert called.json()["result"]["structuredContent"]["count"] == 3
    # No stream to offer on GET (or anything but POST): 405, in the API's error envelope.
    got = client.get(MCP_PATH, headers={"accept": "text/event-stream"})
    assert got.status_code == 405 and got.headers["allow"] == "POST"
    assert got.json()["error"] == "METHOD_NOT_ALLOWED"
    assert client.delete(MCP_PATH).status_code == 405
    # The app's RequestGuard covers /mcp like every path: DNS rebinding and cross-site writes.
    rebound = client.post(MCP_PATH, headers={**accept, "host": "evil.example"}, json={})
    assert (rebound.status_code, rebound.json()["error"]) == (400, "INVALID_HOST")
    cross = client.post(MCP_PATH, headers={**accept, "origin": "https://evil.example"}, json={})
    assert (cross.status_code, cross.json()["error"]) == (403, "CROSS_SITE_REQUEST")
    assert _calls(client) == [("list_overdue_invoices", "ok")]  # the refused requests ran no tool


def test_status_names_the_endpoint_and_it_can_be_switched_off(client, tmp_path):
    assert client.get("/api/status").json()["mcp"] == {
        "path": "/mcp", "transport": "streamable-http", "tools": [spec.name for spec in TOOLS]}
    off = tmp_path / "off"
    off.mkdir()
    with TestClient(create_app(_settings(off, BILLHOUND_MCP="0"))) as c:
        assert c.get("/api/status").json()["mcp"] is None
        assert c.post(MCP_PATH, json={}).status_code == 404
        assert c.app.state.mcp is None


def test_without_the_lifespan_the_endpoint_says_so(tmp_path):
    app = create_app(_settings(tmp_path))
    c = TestClient(app)  # no `with`: the app's lifespan never runs
    refused = c.post(MCP_PATH, json={})
    assert (refused.status_code, refused.json()["error"]) == (503, "MCP_NOT_STARTED")
    assert c.get("/api/status").status_code == 200  # the rest of the app is unaffected


def test_the_mcp_setting_is_an_on_off_flag():
    assert load_settings({}).mcp is True
    assert load_settings({"BILLHOUND_MCP": " "}).mcp is True  # blank means the default
    assert load_settings({"BILLHOUND_MCP": "off"}).mcp is False
    with pytest.raises(RuntimeError, match="BILLHOUND_MCP='maybe' is not an on/off setting"):
        load_settings({"BILLHOUND_MCP": "maybe"})


def test_readme_points_at_the_local_mcp_endpoint():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"http://127.0.0.1:{DEFAULT_PORT}{MCP_PATH}" in readme
