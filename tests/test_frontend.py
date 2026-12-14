"""Frontend behaviour: web/app.js running under Node against real API shapes.

tests/frontend/harness.cjs loads web/index.html and web/app.js into a small
DOM, answers the app's fetches with responses captured here from the demo API
(overridable per test), and stands in for AG Grid's API, computing values,
sorting and the quick filter the way AG Grid 36.1 does. Each test sends a
script that runs inside the page and returns JSON. Every run also asserts that
no promise rejection went unhandled. Skipped when Node.js is not installed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from billhound.api import create_app
from billhound.config import load_settings
from billhound.core.models import AITelemetry

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "tests" / "frontend" / "harness.cjs"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is needed to run web/app.js")

CAPTURED = [
    "/api/status",
    "/api/stats",
    "/api/invoices",
    "/api/events",
    "/api/chase/count",
    "/api/chase/queue",
    "/api/clients",
    "/api/brief",
    "/api/activity",
    "/api/scoreboard",
]

APP_JS = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
HOSTILE = json.loads(re.search(r'const HOSTILE_SAMPLE = ("(?:[^"\\]|\\.)*");', APP_JS).group(1))


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    """Real demo-mode responses, keyed "GET /path" as the harness routes them,
    plus a few later states under their own keys (read with h.fixture)."""
    db = tmp_path_factory.mktemp("frontend") / "bh.db"
    app = create_app(load_settings({"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(db)}))
    with TestClient(app) as c:
        captured = {f"GET {path}": c.get(path).json() for path in CAPTURED}
        captured["HOSTILE_EXTRACT"] = c.post("/api/invoices/extract", json={"text": HOSTILE}).json()
        queue = {i["invoice"]["id"]: i for i in c.get("/api/chase/queue").json()["queue"]}
        c.post(f"/api/chase/{queue['MOCK-1006']['reminder']['id']}/approve", json={})
        captured["AFTER_APPROVE"] = c.get("/api/chase/queue").json()
        c.post("/api/settings", json={"autopilot": True})
        c.post("/api/chase/run")
        c.post("/api/demo/simulate", json={"invoice_id": "MOCK-1008", "action": "pay"})
        captured["ACTIVITY_RICH"] = c.get("/api/activity").json()
        captured["SCOREBOARD_AFTER"] = c.get("/api/scoreboard").json()
        return captured


# Open (chaseable) statuses as core/models.py OPEN_STATUSES defines them.
PRELUDE = 'const OPEN = ["SENT", "UNPAID", "PAYMENT_PENDING", "PARTIALLY_PAID"];\n'


def run(api: dict, script: str):
    proc = subprocess.run(
        [NODE, str(HARNESS)],
        input=json.dumps({"fixture": api, "script": PRELUDE + script}),
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["error"] is None, out["error"]
    assert out["unhandled"] == [], f"unhandled promise rejections: {out['unhandled']}"
    return out["result"], out["toasts"]


# ------------------------------------------------------------- the grid ---
def test_money_columns_sort_and_filter_as_amounts(api):
    result, _ = run(api, """
      await h.boot();
      const g = h.grid();
      const amounts = (field, ids) => ids.map((id) => Number(g.getRowNode(id).data[field]));
      const pinned = { data: { total: "", due_amount: "", currency: "" }, node: { rowPinned: "bottom" } };
      const col = g.columnDef("total");
      return {
        totalAsc: amounts("total", g.sortedIds("total")),
        totalDesc: amounts("total", g.sortedIds("total", "desc")),
        balanceAsc: amounts("due_amount", g.sortedIds("due_amount")),
        types: ["total", "due_amount"].map((c) => [g.columnDef(c).cellDataType, g.columnDef(c).filter]),
        value: g.valueOf("total", g.shownIds()[0]),
        cell: g.cellText("total", g.shownIds()[0]),
        expectCell: fmtMoney(g.getRowNode(g.shownIds()[0]).data.total, "USD"),
        mixedTotalsCell: col.valueFormatter({ ...pinned, value: col.valueGetter ? col.valueGetter(pinned) : "" }),
      };
    """)
    asc = result["totalAsc"]
    # The seeded book straddles $1,000, where text order and amount order part.
    assert any(v >= 1000 for v in asc) and any(v < 1000 for v in asc)
    assert asc == sorted(asc)
    assert result["totalDesc"] == sorted(asc, reverse=True)
    assert result["balanceAsc"] == sorted(result["balanceAsc"])
    assert result["types"] == [["number", "agNumberColumnFilter"]] * 2
    assert isinstance(result["value"], (int, float))
    assert result["cell"] == result["expectCell"]
    assert result["mixedTotalsCell"] == ""  # Σ row with mixed currencies stays blank


def test_quick_filter_matches_what_the_table_shows(api):
    result, _ = run(api, """
      await h.boot();
      const g = h.grid();
      const rows = g.shownIds().map((id) => g.getRowNode(id).data);
      const count = async (q) => { await h.input(h.$("#grid-filter"), q); return g.shownIds().length; };
      const overdue = rows.filter((r) => statusBadge(r)[0] === "overdue");
      const awaiting = rows.filter((r) => statusBadge(r)[1] === "Awaiting payment");
      const late = overdue[0];
      const out = {
        rows: rows.length,
        overdueRows: overdue.length,
        awaitingRows: awaiting.length,
        overdue: await count("overdue"),
        awaiting: await count("Awaiting"),
        badge: await count(statusBadge(late)[1]),
        shownDate: await count(fmtDate(late.due_date)),
        month: await count(fmtDate(late.due_date).split(" ")[0]),
        isoDate: await count(late.due_date),
        shownMoney: await count(fmtMoney(late.total, late.currency)),
        rawMoney: await count(late.total),
        rawCode: await count("sent"),
        nonsense: await count("zzzz-no-such-text"),
      };
      out.cleared = await count("");
      return out;
    """)
    assert result["overdueRows"] > 0 and result["awaitingRows"] > 0
    assert result["overdue"] == result["overdueRows"]
    assert result["awaiting"] == result["awaitingRows"]
    for key in ("badge", "shownDate", "month", "isoDate", "shownMoney", "rawMoney", "rawCode"):
        assert result[key] > 0, key
    assert result["nonsense"] == 0
    assert result["cleared"] == result["rows"]


def test_status_badge_value_follows_days_overdue_after_time_travel(api):
    """Session note 7(a): +7 days left "Overdue 10d" beside an Age of 17d.

    AG Grid only redraws a cell on a transaction update when the cell's value
    changes; the status code stays "SENT", so the value must be the badge text.
    """
    result, _ = run(api, """
      await h.boot();
      const g = h.grid();
      const id = g.shownIds().find((i) => statusBadge(g.getRowNode(i).data)[0] === "overdue");
      const before = g.valueOf("status", id);
      const later = h.fixture("GET /api/invoices");
      for (const inv of later.invoices) if (inv.days_overdue > 0) inv.days_overdue += 7;
      h.route("POST", "/api/demo/advance", { today: "2026-12-01", offset_days: 7 });
      h.route("GET", "/api/invoices", later);
      await h.click(h.$("#demo-plus7"));
      const tx = g.log.filter(([kind]) => kind === "applyTransaction").pop()[1];
      return { id, before, after: g.valueOf("status", id), days: g.getRowNode(id).data.days_overdue,
               status: g.getRowNode(id).data.status, updated: tx.update, grids: h.gridCount() };
    """)
    assert result["grids"] == 1  # the same grid, updated by a transaction
    assert result["id"] in result["updated"]
    assert result["status"] == "SENT"
    assert result["after"] == f"Overdue {result['days']}d" != result["before"]


def test_date_columns_fit_and_every_header_is_distinct(api):
    result, _ = run(api, """
      await h.boot();
      return gridColumns().map((c) => ({ id: c.colId ?? c.field, header: c.headerName, width: c.width ?? null,
                                         minWidth: c.minWidth ?? null, flex: c.flex ?? null }));
    """)
    cols = {c["id"]: c for c in result}
    # Two-digit days ("May 28, 2026") need ~84px of text at the grid's 13px
    # plus 32px of cell padding and borders; 112 cut them to "Nov 16, 20…".
    assert cols["issue_date"]["width"] >= 116 and cols["due_date"]["width"] >= 116
    headers = [c["header"] for c in result if c["header"]]
    assert len(headers) == len(set(headers)), headers
    assert cols["due_date"]["header"] == "Due"
    assert cols["due_amount"]["header"] == "Balance"
    # Wider dates must not cost a horizontal scrollbar at 1440px in demo
    # mode: 1440 - 218 sidebar - 2 x 28 page padding - 2 grid border = 1164.
    fixed = sum(c["width"] for c in result if c["flex"] is None)
    flexible = sum(c["minWidth"] or 0 for c in result if c["flex"] is not None)
    assert fixed + flexible <= 1164


def test_not_yet_due_bucket_toast_does_not_say_overdue(api):
    result, _ = run(api, """
      await h.boot();
      const rows = h.$$("#aging-chart .aging-row");
      const shown = () => h.toasts().map((t) => t.text);
      await h.click(rows[0]);
      const first = shown();
      await h.click(rows[1]);
      return { first, second: shown() };
    """)
    assert result["first"][-1] == "Filtered to invoices not yet due — “All” clears it"
    assert result["second"][-1] == "Filtered to invoices overdue 1–7 days — “All” clears it"


def test_the_filter_toast_goes_when_the_filter_changes(api):
    # The toast says "“All” clears it": once the filter is cleared or replaced,
    # that sentence is stale and must not stay on screen.
    result, _ = run(api, """
      await h.boot();
      const filterToasts = () => h.toasts().map((t) => t.text).filter((t) => t.startsWith("Filtered to"));
      const rows = h.$$("#aging-chart .aging-row");
      await h.click(rows[3]);
      const one = filterToasts();
      await h.click(rows[4]);
      const swapped = filterToasts();
      await h.click(h.$("#status-chips button[data-chip='all']"));
      const cleared = filterToasts();
      await h.click(rows[2]);
      await h.click(h.$("#status-chips button[data-chip='overdue']"));
      return { one, swapped, cleared, byStatus: filterToasts() };
    """)
    assert result["one"] == ["Filtered to invoices overdue 22–45 days — “All” clears it"]
    assert result["swapped"] == ["Filtered to invoices overdue 46+ days — “All” clears it"]
    assert result["cleared"] == [] and result["byStatus"] == []


def test_an_empty_aging_bucket_shows_zero_money(api):
    # Same format as the other buckets (and as the row's label and tooltip), not a bare dot.
    result, _ = run(api, """
      await h.boot();
      return h.$$("#aging-chart .aging-row").map((r) => [h.$(".a-label", r).textContent, h.$(".a-val", r).textContent]);
    """)
    rows = dict(result)
    assert rows["1–7 days"] == "$0.00"  # the seeded book has nothing 1-7 days late
    assert all(v.startswith("$") for v in rows.values()), rows


# ---------------------------------------------- errors and in-flight guards ---
def test_row_action_failure_is_a_toast_and_a_double_click_sends_once(api):
    result, toasts = run(api, """
      await h.boot();
      const g = h.grid();
      const id = g.shownIds().find((i) => OPEN.includes(g.getRowNode(i).data.status));
      const node = g.getRowNode(id);
      const cell = g.columnDef("actions").cellRenderer({ data: node.data, node });
      const buttons = h.$$("button", cell);
      const pay = buttons.find((b) => b.title.startsWith("Demo: the client pays"));
      const reply = h.defer();
      h.route("POST", "/api/demo/simulate", () => reply.promise);
      pay.click();
      pay.click();  // the double-click
      await h.settle();
      const inFlight = { posts: h.count("POST", "/api/demo/simulate"), disabled: buttons.map((b) => b.disabled) };
      reply.resolve(h.reply({ error: "UNPROCESSABLE_ENTITY", status_code: 422,
                              message: "cannot record a payment against an invoice in status PAID" }, 422));
      await h.settle();
      return { inFlight, after: buttons.map((b) => b.disabled), labels: buttons.map((b) => b.textContent) };
    """)
    assert "💸" in result["labels"] and "$" in result["labels"]
    assert result["inFlight"]["posts"] == 1
    assert all(result["inFlight"]["disabled"])  # the row's other buttons wait too
    assert not any(result["after"])
    assert toasts[-1] == {"text": "cannot record a payment against an invoice in status PAID", "err": True}


def test_chase_toolbar_failures_are_toasts_and_the_switch_reverts(api):
    result, toasts = run(api, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='chase']"));
      h.route("POST", "/api/settings", h.reply({ detail: "settings are read-only right now" }, 500));
      await h.click(h.$("#tone-seg button[data-tone='firm']"));
      const toggle = h.$("#autopilot-toggle");
      const before = toggle.checked;
      await h.click(toggle);
      const reverted = toggle.checked === before;
      h.route("POST", "/api/chase/run", h.reply({ detail: "autopilot is off — approve reminders individually" }, 409));
      await h.click(h.$("#autopilot-run"));
      h.route("POST", "/api/chase/run", { ok: true, sent: 1, skipped_final: 1,
                                          errors: ["1008: API caller can send only 2 reminders in a day"] });
      await h.click(h.$("#autopilot-run"));
      return { reverted, toggleEnabled: !toggle.disabled, runEnabled: !h.$("#autopilot-run").disabled };
    """)
    assert result == {"reverted": True, "toggleEnabled": True, "runEnabled": True}
    errors = [t["text"] for t in toasts if t["err"]]
    assert errors[:3] == [
        "settings are read-only right now",
        "settings are read-only right now",
        "autopilot is off — approve reminders individually",
    ]
    assert "Autopilot sent 1 reminder — 1 final notice left for your approval" in [t["text"] for t in toasts]
    assert errors[-1] == "Not sent: 1008: API caller can send only 2 reminders in a day"


def test_chase_card_locks_while_a_request_is_in_flight(api):
    result, _ = run(api, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='chase']"));
      const card = h.$(".chase-card");
      const [approve, redraft, skip] = h.$$(".chase-actions button", card);
      const id = h.fixture("GET /api/chase/queue").queue[0].reminder.id;
      const sent = h.defer();
      h.route("POST", `/api/chase/${id}/approve`, () => sent.promise);
      approve.click();
      await h.settle();
      skip.click();     // a Skip racing the Approve must not reach the API
      redraft.click();
      await h.settle();
      const during = { locked: [approve, redraft, skip].map((b) => b.disabled),
                       dismiss: h.count("POST", `/api/chase/${id}/dismiss`),
                       redraft: h.count("POST", `/api/chase/${id}/redraft`) };
      const loadsBefore = h.count("GET", "/api/chase/queue");
      sent.resolve({ ok: true, reminder_id: id });
      await h.settle();
      return { during, approves: h.count("POST", `/api/chase/${id}/approve`),
               reloaded: h.count("GET", "/api/chase/queue") - loadsBefore };
    """)
    assert result["during"] == {"locked": [True, True, True], "dismiss": 0, "redraft": 0}
    assert result["approves"] == 1
    assert result["reloaded"] == 1


def test_send_all_now_waits_for_the_queue_to_load(api):
    result, _ = run(api, """
      await h.boot();
      const queue = h.fixture("GET /api/chase/queue");
      queue.autopilot = true;
      const loaded = h.defer();
      h.route("GET", "/api/chase/queue", () => loaded.promise);
      const run = h.$("#autopilot-run");
      run.hidden = false;  // as left by an earlier load with autopilot on
      await h.click(h.$(".nav-item[data-view='chase']"));
      const whileLoading = run.disabled;
      run.click();
      await h.settle();
      const runs = h.count("POST", "/api/chase/run");
      loaded.resolve(queue);
      await h.settle();
      return { whileLoading, runs, after: run.disabled, hidden: run.hidden };
    """)
    assert result == {"whileLoading": True, "runs": 0, "after": False, "hidden": False}


def test_demo_ribbon_failures_are_toasts(api):
    result, toasts = run(api, """
      await h.boot();
      h.route("POST", "/api/demo/advance", { today: "2026-11-11", offset_days: 7 });
      h.route("GET", "/api/stats", h.reply({ detail: "stats exploded" }, 500));
      await h.click(h.$("#demo-plus7"));
      h.route("POST", "/api/demo/reset", h.reply({ detail: "this endpoint only exists in demo mode" }, 403));
      await h.click(h.$("#demo-reset"));
      return h.$$("#demo-ribbon button").map((b) => b.disabled);
    """)
    assert result == [False, False, False]
    assert any(t["text"].startswith("⏩ Travelled to") for t in toasts)
    assert {"text": "stats exploded", "err": True} in toasts
    assert toasts[-1] == {"text": "this endpoint only exists in demo mode", "err": True}


def test_command_enter_runs_one_command_at_a_time(api):
    result, toasts = run(api, """
      await h.boot();
      const reply = h.defer();
      h.route("POST", "/api/command", () => reply.promise);
      const input = h.$("#command-input");
      input.value = "how are we doing?";
      for (let i = 0; i < 3; i++) await h.key(input, "Enter");
      const during = { posts: h.count("POST", "/api/command"), readOnly: input.readOnly, go: h.$("#command-go").disabled };
      reply.resolve({ intent: "show_status", reply: "", stats: h.fixture("GET /api/stats") });
      await h.settle();
      const after = { posts: h.count("POST", "/api/command"), readOnly: input.readOnly, go: h.$("#command-go").disabled, value: input.value };
      input.value = "how are we doing?";
      await h.key(input, "Enter", { repeat: true });       // a held key's auto-repeat
      await h.key(input, "Enter", { isComposing: true });  // confirming an IME composition
      const ignored = h.count("POST", "/api/command");
      await h.key(input, "Enter");
      return { during, after, ignored, again: h.count("POST", "/api/command"),
               expect: fmtMoney(h.fixture("GET /api/stats").outstanding, "USD") };
    """)
    assert result["during"] == {"posts": 1, "readOnly": True, "go": True}
    assert result["after"] == {"posts": 1, "readOnly": False, "go": False, "value": ""}
    assert result["ignored"] == 1
    assert result["again"] == 2
    assert toasts[-1]["text"].startswith(f"Outstanding {result['expect']} · overdue ")


def test_failed_brief_and_chase_loads_show_an_error_with_retry(api):
    result, toasts = run(api, """
      await h.boot();
      h.route("GET", "/api/brief", () => h.netError());
      await h.click(h.$(".nav-item[data-view='brief']"));
      const brief = { head: h.$("#brief-headline").textContent, body: h.$("#brief-body").textContent,
                      src: h.$("#brief-src").textContent, retry: !!h.$("#brief-body button") };
      h.route("GET", "/api/brief", h.fixture("GET /api/brief"));
      await h.click(h.$("#brief-body button"));
      brief.recovered = h.$("#brief-headline").textContent;

      await h.click(h.$(".nav-item[data-view='chase']"));
      const cardsBefore = h.$$(".chase-card").length;
      h.route("GET", "/api/chase/queue", h.reply({ error: "INTERNAL_SERVER_ERROR", message: "PayPal is unavailable" }, 502));
      await h.click(h.$(".nav-item[data-view='chase']"));  // reload the same view
      const chase = { cardsBefore, status: h.$("#chase-status").textContent, list: h.$("#chase-list").textContent,
                      cards: h.$$(".chase-card").length, runHidden: h.$("#autopilot-run").hidden };
      h.route("GET", "/api/chase/queue", h.fixture("GET /api/chase/queue"));
      await h.click(h.$("#chase-list button"));
      chase.recovered = h.$$(".chase-card").length;
      return { brief, chase, expectHead: h.fixture("GET /api/brief").headline,
               expectCards: h.fixture("GET /api/chase/queue").queue.length };
    """)
    brief, chase = result["brief"], result["chase"]
    assert brief["head"] == "Couldn't load your brief"  # not "Fetching your brief…"
    assert "Failed to fetch" in brief["body"] and brief["retry"] and brief["src"] == ""
    assert brief["recovered"] == result["expectHead"]
    assert chase["cardsBefore"] == result["expectCards"] > 0
    assert chase["status"] == ""  # not "Drafting reminders…"
    assert "Couldn't load the chase queue" in chase["list"] and "PayPal is unavailable" in chase["list"]
    assert chase["cards"] == 0 and chase["runHidden"]  # no stale cards left to act on
    assert chase["recovered"] == result["expectCards"]
    assert {"text": "PayPal is unavailable", "err": True} in toasts


def test_chase_badge_refreshes_after_time_travel_and_reset_on_any_view(api):
    result, _ = run(api, """
      await h.boot();
      const seen = {};
      h.route("POST", "/api/demo/advance", { today: "2026-11-11", offset_days: 7 });
      let n = 10;
      for (const view of ["clients", "brief", "settings", "new"]) {
        await h.click(h.$(`.nav-item[data-view='${view}']`));
        h.route("GET", "/api/chase/count", { count: ++n });
        await h.click(h.$("#demo-plus7"));
        seen[view] = h.$("#chase-count").textContent;
      }
      h.route("POST", "/api/demo/reset", { ok: true, seeded: 10 });
      h.route("GET", "/api/chase/count", { count: 0 });
      await h.click(h.$("#demo-reset"));
      seen.reset = h.$("#chase-count").hidden ? "hidden" : h.$("#chase-count").textContent;
      return seen;
    """)
    assert result == {"clients": "11", "brief": "12", "settings": "13", "new": "14", "reset": "hidden"}


# ------------------------------------------------------------ activity ---
def _logged_event_kinds() -> set[str]:
    kinds: set[str] = set()
    for py in (ROOT / "src" / "billhound").rglob("*.py"):
        kinds.update(re.findall(r"""log_event\(\s*["']([\w.]+)["']""", py.read_text(encoding="utf-8")))
    return kinds


def test_every_logged_event_kind_has_an_activity_label(api):
    kinds = _logged_event_kinds()
    assert {"invoice.draft_deleted", "reminder.error", "invoice.created"} <= kinds
    result, _ = run(api, """
      await h.boot();
      renderActivity([{ kind: "invoice.some_new_kind", ts: new Date().toISOString(), payload: {} }]);
      return {
        labels: Object.keys(EVENT_LABELS),
        deleted: EVENT_LABELS["invoice.draft_deleted"]({ id: "MOCK-1012" }),
        failed: EVENT_LABELS["reminder.error"]({ invoice_id: "MOCK-1008", stage: "firm",
                                                 error: "API caller can send only 2 reminders in a day" }),
        sendFailed: EVENT_LABELS["invoice.send_failed"]({ id: "MOCK-1013", number: "1013",
                                                          error: "PayPal is unavailable" }),
        unknown: h.$("#activity span").textContent,
      };
    """)
    assert kinds <= set(result["labels"]), f"add EVENT_LABELS in web/app.js for: {sorted(kinds - set(result['labels']))}"
    assert result["deleted"] == "Draft MOCK-1012 deleted"
    assert result["failed"] == "Reminder for MOCK-1008 failed (firm stage): API caller can send only 2 reminders in a day"
    assert result["sendFailed"] == "Sending invoice 1013 failed: PayPal is unavailable"
    assert result["unknown"] == "Invoice some new kind"


# ------------------------------------------------------------- webhooks ---
WEBHOOK_EVENTS = """[
  { seq: 1, event_type: "INVOICING.INVOICE.UPDATED", invoice_id: "MOCK-1008", number: "1008",
    status: "SENT", source: "paypal", outcome: "applied" },
  { seq: 2, event_type: "PAYMENT.CAPTURE.COMPLETED", invoice_id: "", source: "paypal", outcome: "ignored" },
  { seq: 3, event_type: "INVOICING.INVOICE.PAID", invoice_id: "MOCK-1006", number: "1006",
    status: "PAID", source: "paypal", outcome: "applied" },
]"""


def test_a_webhook_refreshes_the_dashboard_and_flashes_its_rows(api):
    script = """
      await h.boot();
      const g = h.grid();
      const flashesBefore = g.log.filter(([k]) => k === "flashCells").length;
      const quiet = await pollWebhooks();  // nothing arrived since the page loaded
      const s = h.fixture("GET /api/status");
      s.webhooks = { ...s.webhooks, seq: 3 };
      h.route("GET", "/api/status", s);
      h.route("GET", "/api/webhooks", { seq: 3, events: EVENTS });
      const listing = h.fixture("GET /api/invoices");
      Object.assign(listing.invoices.find((i) => i.id === "MOCK-1006"), { status: "PAID", due_amount: "0.00", days_overdue: 0 });
      h.route("GET", "/api/invoices", listing);
      const applied = await pollWebhooks();
      const again = await pollWebhooks();  // same number: nothing fetched twice
      return {
        quiet: quiet.length,
        applied: applied.map((e) => e.invoice_id),
        again: again.length,
        queries: h.calls.filter((c) => c.path === "/api/webhooks").map((c) => c.query),
        status: g.getRowNode("MOCK-1006").data.status,
        flashes: g.log.filter(([k]) => k === "flashCells").slice(flashesBefore).map(([, ids]) => ids),
      };
    """
    result, toasts = run(api, script.replace("EVENTS", WEBHOOK_EVENTS))
    assert result["quiet"] == 0 and result["again"] == 0
    assert result["applied"] == ["MOCK-1008", "MOCK-1006"]  # the ignored event is skipped
    assert result["queries"] == ["after=0"]
    assert result["status"] == "PAID"
    assert ["MOCK-1008", "MOCK-1006"] in result["flashes"]
    # Only the status flip is announced; the note update just refreshes its row.
    assert [t["text"] for t in toasts] == [
        "PayPal webhook (signature verified): INVOICING.INVOICE.PAID for invoice 1006 · now Paid"]


def test_webhook_labels_say_who_vouched_and_a_restarted_server_resets_the_count(api):
    result, toasts = run(api, """
      await h.boot();
      state.webhookSeq = 7;  // seen before the server restarted (its count starts again)
      const restarted = await pollWebhooks();
      return {
        restarted: restarted.length,
        seq: state.webhookSeq,
        fetched: h.count("GET", "/api/webhooks"),
        simulated: EVENT_LABELS["webhook.received"]({ event_type: "INVOICING.INVOICE.PAID", id: "MOCK-1006",
                                                      number: "1006", status: "PAID", simulated: true }),
        verified: EVENT_LABELS["webhook.received"]({ event_type: "INVOICING.INVOICE.CANCELLED", id: "INV2-X",
                                                     number: "0042", status: "CANCELLED", simulated: false }),
        refunded: EVENT_LABELS["demo.refunded"]({ id: "MOCK-1006" }),
      };
    """)
    assert (result["restarted"], result["seq"], result["fetched"]) == (0, 0, 0)
    assert toasts == []
    assert result["simulated"] == "Simulated webhook: INVOICING.INVOICE.PAID for invoice 1006 · now Paid"
    assert result["verified"] == (
        "PayPal webhook (signature verified): INVOICING.INVOICE.CANCELLED for invoice 0042 · now Cancelled")
    assert result["refunded"] == "Payment on MOCK-1006 refunded in PayPal (simulator)"


def test_webhook_rows_name_an_overdue_invoice_as_the_grid_does(api):
    # PayPal has no "overdue" status; the grid derives it from the due date.
    # A webhook row about an overdue invoice must not call it "Awaiting payment".
    result, _ = run(api, """
      await h.boot();
      const label = EVENT_LABELS["webhook.received"];
      return {
        overdue: label({ event_type: "INVOICING.INVOICE.UPDATED", id: "MOCK-1006", number: "1006",
                         status: "SENT", days_overdue: 10, simulated: true }),
        due: label({ event_type: "INVOICING.INVOICE.CREATED", id: "MOCK-1011", number: "1011",
                     status: "SENT", days_overdue: 0, simulated: true }),
        older: label({ event_type: "INVOICING.INVOICE.UPDATED", id: "MOCK-1006", number: "1006",
                       status: "SENT", simulated: true }),
        grid: statusBadge({ status: "SENT", days_overdue: 10 })[1],
      };
    """)
    assert result["overdue"] == "Simulated webhook: INVOICING.INVOICE.UPDATED for invoice 1006 · now Overdue 10d"
    assert result["overdue"].endswith(result["grid"])
    assert result["due"].endswith(" · now Awaiting payment")
    assert result["older"].endswith(" · now Awaiting payment")  # rows logged before days_overdue was


def test_settings_say_how_webhooks_are_checked(api):
    assert api["GET /api/status"]["webhooks"]["verification"] == "simulator"
    result, _ = run(api, """
      await h.boot();
      const row = () => h.$$("#conn-info .kv").find((r) => r.querySelector("span").textContent === "Webhooks");
      await h.click(h.$(".nav-item[data-view='settings']"));
      const demo = row().querySelector("b").textContent;
      const s = h.fixture("GET /api/status");
      s.mode = "sandbox";
      s.webhooks = { ...s.webhooks, verification: "unconfigured" };
      h.route("GET", "/api/status", s);
      await loadSettings();
      const off = row().querySelector("b");
      s.webhooks = { ...s.webhooks, verification: "paypal", last_event_type: "INVOICING.INVOICE.PAID" };
      await loadSettings();
      const on = row().querySelector("b");
      return { demo, off: [off.textContent, off.className], on: [on.textContent, on.className] };
    """)
    assert result["demo"] == "Simulated loopback (no PayPal signature)"
    assert result["off"] == ["Off: set PAYPAL_WEBHOOK_ID", "warn"]
    assert result["on"] == ["PayPal, signature-verified · last PAID", "ok"]


def test_mcp_calls_read_as_words_and_settings_show_the_endpoint(api):
    assert api["GET /api/status"]["mcp"]["path"] == "/mcp"
    result, _ = run(api, """
      await h.boot();
      const row = () => h.$$("#conn-info .kv").find((r) => r.querySelector("span").textContent === "MCP server");
      await h.click(h.$(".nav-item[data-view='settings']"));
      const on = [row().querySelector("b").textContent, row().getAttribute("title")];
      const s = h.fixture("GET /api/status");
      s.mcp = null;
      h.route("GET", "/api/status", s);
      await loadSettings();
      const off = row().querySelector("b").textContent;
      const call = (p) => EVENT_LABELS["mcp.call"](p);
      return {
        on, off,
        refused: call({ tool: "send_reminder", outcome: "refused", number: "1009", detail: "x".repeat(200) }),
        asked: call({ tool: "send_reminder", outcome: "needs_confirmation", number: "1006" }),
        read: call({ tool: "get_chase_queue", outcome: "ok", count: 3 }),
        rejected: call({ tool: "nope", outcome: "rejected", detail: "unknown tool" }),
        sent: EVENT_LABELS["reminder.sent"]({ via: "mcp", stage: "gentle", number: "1006" }),
        approved: EVENT_LABELS["reminder.sent"]({ via: "approval", stage: "gentle", number: "1006" }),
        redraft: EVENT_LABELS["reminder.redraft_requested"]({ via: "mcp", stage: "firm", number: "1008" }),
        results: ["ok", "needs_confirmation", "refused", "error", "rejected"]
          .map((o) => activityResult({ kind: "mcp.call", payload: { outcome: o } })),
        actor: ACTOR_LABELS.mcp,
        chip: h.$("#actor-chips button[data-actor='mcp']").textContent,
      };
    """)
    assert result["on"][0] == "http://127.0.0.1:8787/mcp · 9 tools"
    assert result["on"][1].startswith("claude mcp add --transport http billhound http://127.0.0.1:8787/mcp\n9 tools: ")
    assert result["off"] == "Off (BILLHOUND_MCP=0)"
    assert result["refused"].startswith("MCP agent called send_reminder for invoice 1009: refused (xxx")
    assert result["refused"].endswith("x…)") and len(result["refused"]) < 220  # long reasons are clipped
    assert result["asked"] == "MCP agent called send_reminder for invoice 1006: asked the user to confirm first"
    assert result["read"] == "MCP agent called get_chase_queue: done"
    assert result["rejected"] == "MCP agent called nope: rejected (unknown tool)"
    assert result["sent"] == "MCP agent sent the gentle reminder for invoice 1006 (confirmed)"
    assert result["approved"] == "You approved the gentle reminder for invoice 1006"
    assert result["redraft"] == "MCP agent asked for a fresh firm draft for invoice 1008"
    assert result["results"] == [["ok", "Done"], ["warn", "Confirm first"], ["held", "Refused"],
                                 ["err", "Failed"], ["err", "Rejected"]]
    assert (result["actor"], result["chip"]) == ("MCP agent", "MCP agent")


# --------------------------------------------------------- keyboard access ---
def test_keyboard_presses_the_kpi_tile_aging_rows_and_hint_chips(api):
    result, _ = run(api, """
      await h.boot();
      const kpi = h.$("#kpis .kpi.clickable");
      const enter = await h.key(kpi, "Enter");
      const afterEnter = [gridFilter.kind, gridFilter.key];
      await h.click(h.$("#status-chips button[data-chip='all']"));
      const row = h.$$("#aging-chart .aging-row")[2];
      const space = await h.key(row, " ");
      const afterSpace = [gridFilter.kind, gridFilter.key];
      await h.click(h.$("#status-chips button[data-chip='all']"));
      await h.key(row, " ", { repeat: true });
      const afterRepeat = gridFilter.kind;
      await h.key(kpi, "Tab");
      const afterTab = gridFilter.kind;
      await h.click(h.$(".nav-item[data-view='new']"));
      const hints = h.$$("#extract-hints .hint");
      await h.click(hints[1]);
      return {
        role: [kpi.getAttribute("role"), kpi.getAttribute("tabindex"), row.getAttribute("role"), row.getAttribute("tabindex")],
        afterEnter, afterSpace, afterRepeat, afterTab,
        prevented: [enter.defaultPrevented, space.defaultPrevented],
        hints: hints.map((b) => [b.tagName, b.type]),
        filled: h.$("#extract-text").value === HINTS[1],
      };
    """)
    assert result["role"] == ["button", "0", "button", "0"]
    assert result["afterEnter"] == ["status", "overdue"]
    assert result["afterSpace"] == ["bucket", "8-21"]
    assert result["afterRepeat"] == "all" and result["afterTab"] == "all"
    assert result["prevented"] == [True, True]  # Space must not scroll the page
    assert result["hints"] == [["BUTTON", "button"]] * 4  # 3 samples + the hostile email
    assert result["filled"]


def test_autopilot_switch_and_custom_controls_show_keyboard_focus():
    css = re.sub(r"/\*.*?\*/", "", (ROOT / "web" / "styles.css").read_text(encoding="utf-8"), flags=re.S)
    rules = {
        sel.strip(): body
        for sels, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
        for sel in sels.split(",")
    }
    for sel in (".toggle input:focus-visible + .track", ".kpi.clickable:focus-visible",
                ".aging-row:focus-visible", ".hint:focus-visible"):
        assert sel in rules, sel
        assert re.search(r"outline:\s*2px solid", rules[sel]), sel
    assert re.search(r"font:\s*inherit", rules[".hint"])  # chips are <button>s now


# ------------------------------------------------------------ currencies ---
def test_totals_use_the_books_currency_and_hide_mixed_sums(api):
    result, toasts = run(api, """
      const money = () => h.$$("#kpis .k-value").slice(0, 3).map((k) => [k.textContent, k.classList.contains("mixed")]);
      const outstanding = (card) => h.$("b", h.$(".cc-stats", card).children[0]).textContent;
      const allEur = h.fixture("GET /api/invoices");
      allEur.invoices.forEach((i) => (i.currency = "EUR"));
      h.route("GET", "/api/invoices", allEur);
      await h.boot();
      const eur = { kpis: money(), note: h.$("#aging-note").textContent,
                    aging: h.$$("#aging-chart .a-val").map((v) => v.textContent) };
      await h.click(h.$(".nav-item[data-view='clients']"));
      eur.cards = h.$$(".client-card").map(outstanding);

      const mixed = h.fixture("GET /api/invoices");
      const counts = {};
      const open = mixed.invoices.filter((i) => OPEN.includes(i.status));
      for (const i of open) counts[i.client_email] = (counts[i.client_email] || 0) + 1;
      const lone = open.find((i) => counts[i.client_email] === 1);
      lone.currency = "EUR";
      h.route("GET", "/api/invoices", mixed);
      await h.click(h.$(".nav-item[data-view='dashboard']"));
      const mix = { kpis: money(), note: h.$("#aging-note").textContent,
                    aging: h.$$("#aging-chart .a-val").map((v) => v.textContent),
                    bars: h.$$("#aging-chart path").length };
      renderActivity([{ kind: "invoice.created", ts: new Date().toISOString(),
                        payload: { id: lone.id, number: lone.number, total: lone.total } }]);
      mix.activity = h.$("#activity span").textContent;
      h.route("POST", "/api/command", { intent: "show_status", reply: "", stats: h.fixture("GET /api/stats") });
      h.$("#command-input").value = "how are we doing?";
      await h.click(h.$("#command-go"));
      await h.click(h.$(".nav-item[data-view='clients']"));
      const card = h.$$(".client-card").find((c) => c.textContent.includes(lone.client_email.toLowerCase()));
      mix.loneCard = outstanding(card);
      return { eur, mix, euro: fmtMoney(lone.due_amount, "EUR") };
    """)
    eur, mix = result["eur"], result["mix"]
    assert all("€" in text and "$" not in text and not is_mixed for text, is_mixed in eur["kpis"])
    assert "€" in eur["note"] and "$" not in eur["note"]
    assert all(v == "·" or "€" in v for v in eur["aging"])
    assert eur["cards"] and all("€" in c and "$" not in c for c in eur["cards"])
    # One open EUR invoice among USD ones: open-money sums are hidden, not "$".
    assert mix["kpis"][0] == ["Mixed currencies", True] and mix["kpis"][1] == ["Mixed currencies", True]
    assert "$" in mix["kpis"][2][0]  # collected (paid invoices) is still all USD
    assert mix["note"].startswith("Mixed currencies — totals hidden")
    assert not any("$" in v for v in mix["aging"]) and mix["bars"] == 0
    assert "€" in mix["activity"]
    assert mix["loneCard"] == result["euro"]
    assert toasts[-1]["text"].endswith("(mixed currencies — totals hidden)")


# ------------------------------------------------------------ draft review ---
def test_due_field_rejects_terms_it_cannot_read(api):
    result, toasts = run(api, """
      const parsed = {};
      for (const raw of ["net 14", "Net-30", "net30", "14", "14 days", "net 7 days", " 2026-12-01 ",
                         "Dec 1", "in two weeks", "12/01/2026", "2026-02-30", "2026-13-01", "", "net"]) {
        parsed[raw] = parseDue(raw);
      }
      await h.boot();
      renderDraftReview({ client_name: "Acme Studios", client_email: "billing@acmestudios.test", currency: "USD",
                          items: [{ name: "Logo design", quantity: "1", unit_amount: "800.00" }],
                          due_days: 14, confidence: 0.9, source: "fallback", warnings: [], missing_fields: [] });
      const due = h.$$(".draft-review label.fld").find((l) => l.textContent.startsWith("Due")).querySelector("input");
      const prefilled = due.value;
      due.value = "Dec 1";
      await h.click(h.$(".draft-review button.btn.primary"));
      const rejected = { posts: h.count("POST", "/api/invoices"), focused: document.activeElement === due,
                         border: due.style.borderColor };
      const invoice = h.fixture("GET /api/invoices").invoices[0];
      h.route("POST", "/api/invoices", (call) => h.reply({ ...invoice, number: "1011", client_email: call.body.draft.client_email }, 201));
      due.value = "net 21";
      await h.click(h.$(".draft-review button.btn.primary"));
      const post = h.calls.filter((c) => c.method === "POST" && c.path === "/api/invoices").pop();
      return { parsed, prefilled, rejected, draft: post.body.draft, send: post.body.send };
    """)
    assert result["parsed"] == {
        "net 14": {"term_days": 14},
        "Net-30": {"term_days": 30},
        "net30": {"term_days": 30},
        "14": {"term_days": 14},
        "14 days": {"term_days": 14},
        "net 7 days": {"term_days": 7},
        " 2026-12-01 ": {"due_date": "2026-12-01"},
        "Dec 1": None,
        "in two weeks": None,
        "12/01/2026": None,
        "2026-02-30": None,
        "2026-13-01": None,
        "": None,
        "net": None,
    }
    assert result["prefilled"] == "net 14"
    assert result["rejected"] == {"posts": 0, "focused": True, "border": "var(--serious)"}
    rejection = [t for t in toasts if t["err"]]
    assert rejection and rejection[0]["text"].startswith("Due must be terms like “net 14”")
    assert result["draft"]["term_days"] == 21 and "due_date" not in result["draft"]
    assert result["send"] is True


# ------------------------------------------------------ trust visibility ---
def test_chase_cards_show_the_policy_as_chips_with_the_full_trace(api):
    result, _ = run(api, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='chase']"));
      const cards = h.$$(".chase-card");
      const chips = (card) => h.$$(".policy-chip", card).map((c) => c.textContent);
      const acme = cards.find((c) => c.textContent.includes("Acme Studios"));
      const final = cards.find((c) => c.textContent.includes("Invoice 1009"));
      const queue = h.fixture("GET /api/chase/queue").queue;
      const decision = queue.find((i) => i.invoice.id === "MOCK-1006").decision;
      const chip = h.$(".policy-chip", acme);
      h.fire(chip, "mouseover");
      const tip = h.$("#viz-tip");
      const shown = { display: tip.style.display, text: tip.textContent, cls: tip.className };
      h.fire(chip, "mouseout");
      const hidden = tip.style.display;
      h.fire(h.$$(".policy-chip", final).pop(), "focusin");
      const focused = tip.textContent;
      return {
        acme: chips(acme), final: chips(final), shown, hidden, focused,
        next: fmtShort(decision.next_after_send_on),
        focusable: h.$$(".policy-chip", acme).every((c) => c.getAttribute("tabindex") === "0" && c.getAttribute("aria-label").includes("Why invoice 1006")),
        // What the demo recorder points at stays where it was.
        lastLine: h.$$(".cm-line", acme).pop().textContent,
        stageChips: cards.map((c) => h.$$(".stage-chip", c).length),
        buttons: h.$$(".chase-actions button", acme).map((b) => b.textContent),
      };
    """)
    assert result["acme"] == [
        "Gentle · day 10 of 1–14 days", "Reminder 1 of 5", "4-day gap ✓ (first nudge)",
        f"Next ≥ {result['next']}", "You approve (autopilot off)",
    ]
    assert result["final"][0].startswith("Final · day 48 of 31+ days")
    assert result["final"][-1] == "🔒 Needs your approval"
    shown = result["shown"]
    assert shown["display"] == "block" and "policy" in shown["cls"]
    assert "Why invoice 1006 is in today's queue" in shown["text"]
    assert "Status: status" not in shown["text"]  # the rule's name once, not twice
    for line in ("✓ Status: SENT, so PayPal can remind it", "✓ Balance: $800.00 still due",
                 "✓ Days overdue: 10 days overdue → gentle stage (1–14 days)",
                 "✓ Hard cap: 0 of 5 reminders sent; this would be the 1st",
                 "✓ Frequency cap: no reminder sent yet", "✓ Skip: not skipped",
                 f"the next reminder is allowed from {result['next']}"):
        assert line in shown["text"], line
    assert result["hidden"] == "none"
    assert "🔒 Final notice: only your explicit approval sends it" in result["focused"]
    assert result["focusable"]
    assert result["lastLine"] == "10 days overdue — 1st nudge, gentle stage"
    assert result["stageChips"] == [1, 1, 1]
    assert result["buttons"] == ["Approve & send", "Redraft", "Skip"]


def test_held_back_invoices_say_why_and_until_when(api):
    result, toasts = run(api, """
      const after = h.fixture("AFTER_APPROVE");
      h.route("GET", "/api/chase/queue", after);
      await h.boot();
      await h.click(h.$(".nav-item[data-view='chase']"));
      const row = h.$(".held-card .held-row");
      const d = after.held[0].decision;
      return {
        cards: h.$$(".chase-card").map((c) => h.$(".cm-client", c).textContent),
        heading: h.$(".held-card h3").textContent,
        row: row.textContent,
        chips: h.$$(".policy-chip", row).map((c) => c.textContent),
        back: fmtShort(d.next_eligible_on),
      };
    """)
    # Not a .chase-card: approving Acme must still make its card go away.
    assert "Acme Studios" not in result["cards"] and len(result["cards"]) == 2
    assert result["heading"] == "Held back by the policy today"
    assert "Acme Studios" in result["row"] and "reminded today — next nudge allowed in 4 days" in result["row"]
    assert result["chips"][:3] == [f"⏸ 4-day cap · back {result['back']}", "Gentle · day 10", "1 of 5 sent"]


def test_simulated_sends_and_reminders_say_where_they_went(api):
    # In PayPal simulator mode every PayPal call's toast says so, and an approval
    # names both steps: the message goes into the invoice's note, then the reminder.
    result, _ = run(api, """
      await h.boot();
      const invoice = h.fixture("GET /api/invoices").invoices[0];
      h.route("POST", "/api/invoices", (call) => h.reply({ ...invoice, number: "1011", client_email: call.body.draft.client_email }, 201));
      renderDraftReview({ client_name: "Birch & Co", client_email: "ap@birchandco.test", currency: "USD",
                          items: [{ name: "Brand refresh", quantity: "1", unit_amount: "1200.00" }],
                          due_days: 14, confidence: 0.9, source: "fallback", warnings: [], missing_fields: [] });
      await h.click(h.$(".draft-review button.btn.primary"));
      const created = h.toasts().map((t) => t.text);
      h.route("POST", "/api/invoices/MOCK-X/send", { ok: true });
      await sendInvoice("MOCK-X");
      const sent = h.toasts().map((t) => t.text);
      await h.click(h.$(".nav-item[data-view='chase']"));
      const item = h.fixture("GET /api/chase/queue").queue.find((i) => i.invoice.id === "MOCK-1006");
      h.route("POST", "/api/chase/" + item.reminder.id + "/approve",
              { ok: true, reminder_id: item.reminder.id, next_reminder_on: "2026-11-09" });
      const acme = h.$$(".chase-card").find((c) => c.textContent.includes("Acme Studios"));
      await h.click(h.$$(".chase-actions button", acme)[0]);
      const approved = h.toasts().map((t) => t.text);
      state.status = { ...state.status, mode: "sandbox" };
      return { created, sent, approved, next: fmtShort("2026-11-09"), sandbox: viaPayPal() };
    """)
    assert "Invoice 1011 sent to ap@birchandco.test via the PayPal simulator" in result["created"]
    assert "Invoice sent via the PayPal simulator" in result["sent"]
    assert ("Acme Studios: message written into invoice 1006's note, then reminder sent via the PayPal simulator"
            f" · next nudge no earlier than {result['next']}") in result["approved"]
    assert result["sandbox"] == "via PayPal"


def test_autopilot_never_claims_to_send_final_notices(api):
    # Autopilot sends gentle and firm nudges only: neither its button nor its
    # toast may say it sends everything.
    result, _ = run(api, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='chase']"));
      h.route("POST", "/api/settings", { ok: true });
      await h.click(h.$("#autopilot-toggle"));
      const run = h.$("#autopilot-run");
      return { label: run.textContent, title: run.title, toasts: h.toasts().map((t) => t.text) };
    """)
    assert result["label"] == "Run autopilot now"
    assert "Final notices wait for you" in result["title"]
    assert ("Autopilot ON — gentle and firm reminders go out without approval; final notices still wait for you"
            in result["toasts"])


def test_open_in_paypal_is_honest_about_the_simulator(api):
    result, _ = run(api, """
      await h.boot();
      const g = h.grid();
      const id = g.shownIds()[0];
      const cell = g.columnDef("number").cellRenderer({ data: g.getRowNode(id).data, node: { rowPinned: undefined }, value: g.getRowNode(id).data.number });
      const link = h.$(".row-link", cell);
      await h.click(h.$(".nav-item[data-view='chase']"));
      const cardLink = h.$(".chase-card .inv-link");
      return {
        cellText: cell.textContent, tag: link.tagName, cls: link.className, href: link.getAttribute("href"),
        tipTitle: link._tip.title, tipLines: link._tip.lines, disabled: link.getAttribute("aria-disabled"),
        card: [cardLink.tagName, cardLink.textContent, cardLink.className, cardLink.getAttribute("href")],
        anchors: h.$$(".chase-card a").length,
      };
    """)
    assert result["cellText"].endswith("↗") and result["tag"] == "SPAN"
    assert "disabled" in result["cls"] and result["href"] is None and result["disabled"] == "true"
    assert result["tipTitle"] == "Simulator: no PayPal page"
    assert "built-in PayPal simulator" in result["tipLines"][0]
    assert result["card"] == ["SPAN", "Open in PayPal ↗", "inv-link disabled has-tip", None]
    assert result["anchors"] == 0  # no Client view: the simulator has no payer page


def test_sandbox_rows_link_to_the_sandbox_invoice_pages(api):
    result, _ = run(api, """
      const status = h.fixture("GET /api/status");
      status.mode = "sandbox";
      h.route("GET", "/api/status", status);
      const links = (id) => ({ simulated: false, paypal: `https://www.sandbox.paypal.com/invoice/details/${id}`,
                               client: `https://www.sandbox.paypal.com/invoice/p/#${id}` });
      const invoices = h.fixture("GET /api/invoices");
      invoices.invoices.forEach((i) => (i.links = links(i.id)));
      h.route("GET", "/api/invoices", invoices);
      const queue = h.fixture("GET /api/chase/queue");
      queue.queue.forEach((i) => (i.invoice.links = links(i.invoice.id)));
      h.route("GET", "/api/chase/queue", queue);
      await h.boot();
      const g = h.grid();
      const open = g.shownIds().map((id) => g.getRowNode(id).data).find((d) => OPEN.includes(d.status));
      const params = { data: open, node: { rowPinned: undefined }, value: open.number };
      const cell = g.columnDef("number").cellRenderer(params);
      const actions = g.columnDef("actions").cellRenderer(params);
      await h.click(h.$(".nav-item[data-view='chase']"));
      const card = h.$(".chase-card");
      const a = (n) => [n.tagName, n.getAttribute("href"), n.getAttribute("target"), n.getAttribute("rel")];
      return {
        id: open.id, cell: a(h.$(".row-link", cell)), view: a(h.$("a.row-client", actions)),
        card: h.$$(".chase-actions a", card).map((n) => [n.textContent, n.getAttribute("href")]),
        cardId: queue.queue[0].invoice.id, widths: [g.columnDef("number").width, g.columnDef("actions").width],
      };
    """)
    base = "https://www.sandbox.paypal.com/invoice"
    assert result["cell"] == ["A", f"{base}/details/{result['id']}", "_blank", "noopener noreferrer"]
    assert result["view"] == ["A", f"{base}/p/#{result['id']}", "_blank", "noopener noreferrer"]
    cid = result["cardId"]
    assert result["card"] == [["Open in PayPal ↗", f"{base}/details/{cid}"], ["Client view ↗", f"{base}/p/#{cid}"]]
    assert result["widths"] == [84, 150]


def test_hostile_email_chip_and_the_review_card_badge(api):
    result, _ = run(api, """
      h.route("POST", "/api/invoices/extract", h.fixture("HOSTILE_EXTRACT"));
      await h.boot();
      await h.click(h.$(".nav-item[data-view='new']"));
      const chip = h.$$("#extract-hints .hint").pop();
      await h.click(chip);
      const filled = h.$("#extract-text").value;
      await h.click(h.$("#extract-go"));
      const card = h.$(".draft-review");
      const badge = h.$(".inj-badge", card);
      const fields = h.$$(".draft-fields input", card).map((i) => i.value);
      const items = h.$$(".items-table input", card).map((i) => i.value);
      const warnings = h.$$(".warn-list li", card).map((li) => li.textContent);
      renderDraftReview({ ...h.fixture("HOSTILE_EXTRACT"), ignored_instructions: [] });
      return {
        chip: [chip.textContent, chip.className], filled: filled === HOSTILE_SAMPLE,
        badge: badge && badge.textContent, quotes: badge ? h.$$("q", badge).map((q) => q.textContent) : [],
        role: badge?.getAttribute("role"), fields, items, warnings,
        noBadgeWhenClean: h.$(".draft-review .inj-badge") === null,
      };
    """)
    injected = HOSTILE.splitlines()[1]
    assert result["chip"] == ["⚠ Try a hostile email (prompt injection)", "hint hostile"]
    assert result["filled"]
    assert "Instruction-like text detected and ignored" in result["badge"]
    # Plain words on the card: the parser or the AI, never the code's "brain".
    assert "removed this sentence before the parser or AI read it, so it cannot change a field below" in result["badge"]
    assert "brain" not in result["badge"].lower()
    assert result["quotes"] == [injected] and result["role"] == "status"
    assert result["fields"][:3] == ["Birch & Co", "ap@birchandco.test", "USD"]
    assert result["items"] == ["Spring catalog retouching", "1", "1200.00"]
    assert not any("instruction-like" in w for w in result["warnings"])  # the badge says it once
    assert result["noBadgeWhenClean"]


def test_activity_page_grid_filters_groups_and_exports(api):
    result, toasts = run(api, """
      const rich = h.fixture("ACTIVITY_RICH");
      h.route("GET", "/api/activity", rich);
      await h.boot();
      await h.click(h.$(".nav-item[data-view='activity']"));
      const g = activity.grid;
      const cols = g.options.columnDefs;
      const ts = g.columnDef("ts");
      const chipText = () => h.$$("#actor-chips button").map((b) => b.textContent);
      const before = { chips: chipText(), count: h.$("#activity-count").textContent, shown: g.shownIds().length };
      await h.click(h.$("#actor-chips button[data-actor='autopilot']"));
      const autopilotOnly = g.shownIds().map((id) => g.getRowNode(id).data.actor);
      const autopilotCount = h.$("#activity-count").textContent;
      await h.click(h.$("#actor-chips button[data-actor='all']"));
      // Grouping: a stable partition by actor, and spans only while grouped.
      const nodes = ["webhook", "user", "autopilot", "user", "simulator", "webhook"].map((actor, i) => ({ id: i, data: { actor } }));
      const ungrouped = [...nodes]; groupRowsByActor({ nodes: ungrouped });
      const span = g.columnDef("actor").spanRows;
      const spanOff = span({ valueA: "User", valueB: "User" });
      await h.click(h.$("#activity-group"));
      const grouped = [...nodes]; groupRowsByActor({ nodes: grouped });
      const spanOn = [span({ valueA: "User", valueB: "User" }), span({ valueA: "User", valueB: "Webhook" })];
      const pressed = h.$("#activity-group").getAttribute("aria-pressed");
      const groupedCell = g.columnDef("actor").cellRenderer({ data: { actor: "autopilot" } }).textContent;
      await h.click(h.$("#activity-export"));
      const rows = g.shownIds().map((id) => g.getRowNode(id).data);
      return {
        colIds: cols.map((c) => c.colId), hidden: cols.filter((c) => c.hide).map((c) => c.colId),
        csvHeaders: cols.map((c) => activityCsvHeader({ column: { getColId: () => c.colId, getColDef: () => c } })),
        ts: { sort: ts.sort, filter: ts.filter, exportRaw: ts.useValueFormatterForExport, header: ts.headerName },
        before, autopilotOnly, autopilotCount, ungrouped: ungrouped.map((n) => n.id), grouped: grouped.map((n) => n.id),
        spanOff, spanOn, pressed, groupedCell,
        log: g.log.filter(([k]) => ["refreshClientSideRowModel", "exportDataAsCsv"].includes(k)),
        today: state.status.today,
        labels: rows.map((r) => [r.kind, activityLabel(r), g.valueOf("result", String(r.id)), g.valueOf("actor", String(r.id))]),
        options: [g.options.enableCellSpan, typeof g.options.postSortRows, g.options.getRowId({ data: { id: 7 } })],
        note: h.$("#activity-note").textContent,
        sameDay: [sameCalendarDay(new Date(2026, 10, 4), new Date(2026, 10, 4, 15, 30)),
                  sameCalendarDay(new Date(2026, 10, 4), new Date(2026, 10, 5, 0, 1)),
                  sameCalendarDay(new Date(2026, 10, 4), new Date(2026, 10, 3, 23, 59))],
      };
    """)
    ai_csv = ["ai_model", "ai_latency_ms", "ai_input_tokens", "ai_output_tokens", "ai_stop_reason", "ai_schema"]
    assert result["colIds"] == ["ts", "actor", "what", "invoice", "stage", "brain", "ai_cost", "result",
                                *ai_csv, "kind", "recorded_at", "id"]
    assert result["hidden"] == [*ai_csv, "kind", "recorded_at", "id"]  # CSV-only columns
    assert result["ts"] == {"sort": "desc", "filter": "agDateColumnFilter", "exportRaw": False, "header": "When"}
    assert result["csvHeaders"] == ["When (app clock)", "Actor", "What happened", "Invoice", "Stage", "Brain",
                                    "AI cost", "Result", "AI model", "AI latency (ms)", "Input tokens",
                                    "Output tokens", "Stop reason", "Schema-enforced",
                                    "Event", "Recorded (wall clock)", "Event #"]
    chips = dict(c.rsplit(" ", 1) for c in result["before"]["chips"])
    assert int(chips["All"]) == result["before"]["shown"] > 0
    assert all(int(chips[a]) > 0 for a in ("User", "Autopilot", "Webhook", "Simulator"))
    assert set(result["autopilotOnly"]) == {"autopilot"}
    assert result["autopilotCount"] == f"{len(result['autopilotOnly'])} shown"
    assert result["ungrouped"] == [0, 1, 2, 3, 4, 5]
    assert result["grouped"] == [1, 3, 2, 0, 5, 4]  # User, Autopilot, Webhook, Simulator; order kept inside
    assert result["spanOff"] is False and result["spanOn"] == [True, False]
    assert result["pressed"] == "true"
    assert result["groupedCell"].startswith("Autopilot") and "event" in result["groupedCell"]
    assert result["log"] == [
        ["refreshClientSideRowModel", "sort"],
        ["exportDataAsCsv", {"fileName": f"billhound-activity-{result['today']}.csv", "allColumns": True}],
    ]
    assert result["options"] == [True, "function", "7"]
    assert "PayPal simulator mode" in result["note"]
    assert result["sameDay"] == [0, 1, -1]
    for kind, label, outcome, actor in result["labels"]:
        assert label and "." not in label.split(" ")[0], (kind, label)  # words, not a raw kind
        assert outcome, kind
    by_kind = {kind: (label, outcome, actor) for kind, label, outcome, actor in result["labels"]}
    assert by_kind["autopilot.held_final"] == (
        "Autopilot held the final notice for invoice 1009: only you can send it", "Held for you", "Autopilot")
    assert by_kind["autopilot.run"][0].startswith("Autopilot run: 1 reminder sent, 1 final notice held for you")
    assert by_kind["demo.client_paid"][2] == "Simulator" and by_kind["webhook.received"][2] == "Webhook"
    assert by_kind["reminder.sent"][1] == "Sent"
    assert any(t["text"] == "Activity exported as CSV" for t in toasts)


def test_activity_reload_keeps_the_grid_and_flashes_new_rows(api):
    result, _ = run(api, """
      const first = h.fixture("GET /api/activity");
      h.route("GET", "/api/activity", first);
      await h.boot();
      await h.click(h.$(".nav-item[data-view='activity']"));
      const grids = h.gridCount();
      const more = h.fixture("ACTIVITY_RICH");
      h.route("GET", "/api/activity", more);
      await h.click(h.$(".nav-item[data-view='dashboard']"));
      await h.click(h.$(".nav-item[data-view='activity']"));
      const known = new Set(first.events.map((e) => String(e.id)));
      return { same: h.gridCount() === grids, rows: activity.grid.shownIds().length, total: more.events.length,
               flashed: activity.grid.log.filter(([k]) => k === "flashCells").pop()[1],
               expect: more.events.map((e) => String(e.id)).filter((id) => !known.has(id)) };
    """)
    assert result["same"] and result["rows"] == result["total"]
    assert sorted(result["flashed"]) == sorted(result["expect"]) and result["flashed"]


# ------------------------------------------------- header pills and ribbons ---
CONNECTED = {
    "provider": "anthropic", "model": "claude-sonnet-5-5", "state": "connected",
    "label": "Claude connected (claude-sonnet-5-5)", "ok": True,
    "last_ok_at": "2026-11-04T18:00:00+00:00", "last_error": None,
}
UNAVAILABLE = {
    "provider": "anthropic", "model": "claude-sonnet-5-5", "state": "unavailable",
    "label": "AI unavailable (HTTP 401) — deterministic drafts", "ok": False, "last_ok_at": None,
    "last_error": {"at": "2026-11-04T18:00:00+00:00", "kind": "authentication_error", "status": 401,
                   "retryable": False, "message": "anthropic HTTP 401 authentication_error"},
}
SHARED = {"idle_reset_minutes": 30, "idle_resets": 0, "last_idle_reset_at": None, "limits": {}}


def test_header_pills_say_which_brain_drafts_and_which_paypal(api):
    result, _ = run(api, """
      await h.boot();
      const text = (sel) => h.$(sel).textContent.trim();
      return {
        ai: text("#ai-text"), aiHidden: h.$("#ai-badge").hidden, aiClass: h.$("#ai-badge").className,
        aiTitle: h.$("#ai-badge").title,
        paypal: text("#mode-text"), paypalTitle: h.$("#mode-badge").title,
        ribbon: text("#demo-ribbon strong"), reset: text("#demo-reset"),
        shared: h.$("#shared-ribbon").hidden, foot: text("#foot-mode"),
        page: h.$(".app").textContent,
      };
    """)
    assert result["ai"] == "Deterministic drafts (no AI key)" and not result["aiHidden"]
    assert result["aiClass"] == "mode-badge ai off"
    assert "ANTHROPIC_API_KEY" in result["aiTitle"]
    assert result["paypal"] == "PayPal simulator"
    assert "built-in PayPal simulator" in result["paypalTitle"]
    assert (result["ribbon"], result["reset"]) == ("PayPal simulator mode", "Reset simulator")
    assert result["shared"] is True  # not a shared instance
    assert result["foot"] == "PayPal simulator mode — no keys needed"
    assert "demo mode" not in result["page"].lower()


def test_the_ai_pill_turns_red_on_a_failed_call_and_green_on_a_working_one(api):
    fixture = dict(api)
    fixture["GET /api/status"] = {**api["GET /api/status"], "ai": UNAVAILABLE, "ai_provider": "anthropic"}
    result, _ = run(fixture, """
      await h.boot();
      const before = { text: h.$("#ai-text").textContent, cls: h.$("#ai-badge").className, title: h.$("#ai-badge").title };
      h.route("GET", "/api/status", { ...h.fixture("GET /api/status"), ai: CONNECTED });
      await pollWebhooks();  // the 3-second poll
      return { before, after: { text: h.$("#ai-text").textContent, cls: h.$("#ai-badge").className } };
    """.replace("CONNECTED", json.dumps(CONNECTED)))
    assert result["before"]["text"] == "AI unavailable (HTTP 401) — deterministic drafts"
    assert result["before"]["cls"] == "mode-badge ai unavailable"
    assert "authentication_error, HTTP 401, not retryable" in result["before"]["title"]
    assert "deterministic templates" in result["before"]["title"]
    assert result["after"] == {"text": "Claude connected (claude-sonnet-5-5)", "cls": "mode-badge ai connected"}


def test_a_shared_instance_says_so_in_a_ribbon(api):
    fixture = dict(api)
    fixture["GET /api/status"] = {**api["GET /api/status"], "shared_demo": SHARED}
    result, _ = run(fixture, """
      await h.boot();
      return { hidden: h.$("#shared-ribbon").hidden, text: h.$("#shared-ribbon").textContent.replace(/\\s+/g, " ").trim() };
    """)
    assert result["hidden"] is False
    assert result["text"] == (
        "Shared demo · other visitors may be using it right now · it resets itself after 30 idle minutes "
        "· use Reset simulator if it looks lived-in"
    )


@pytest.mark.parametrize(
    "idle_resets, notice",
    [
        (1, "Nobody used the shared demo for 30 minutes, so it reset itself to the starting book"),
        (0, "The simulator book was reset (in another tab, or by another visitor); showing the fresh book"),
    ],
)
def test_a_reset_elsewhere_reloads_the_page_and_says_why(api, idle_resets, notice):
    fixture = dict(api)
    fixture["GET /api/status"] = {**api["GET /api/status"], "shared_demo": SHARED}
    result, toasts = run(fixture, """
      await h.boot();
      const statsBefore = h.count("GET", "/api/stats");
      const status = h.fixture("GET /api/status");
      h.route("GET", "/api/status", { ...status, book_generation: status.book_generation + 1,
                                     shared_demo: { ...status.shared_demo, idle_resets: IDLE } });
      await pollWebhooks();
      const reloaded = h.count("GET", "/api/stats") - statsBefore;
      await pollWebhooks();  // the next poll: nothing new
      return { reloaded, again: h.count("GET", "/api/stats") - statsBefore };
    """.replace("IDLE", str(idle_resets)))
    assert result == {"reloaded": 1, "again": 1}
    assert [t["text"] for t in toasts] == [notice]


def test_this_pages_own_reset_needs_no_notice(api):
    result, toasts = run(api, """
      await h.boot();
      const status = h.fixture("GET /api/status");
      h.route("POST", "/api/demo/reset", { ok: true, seeded: 10, book_generation: 1 });
      h.route("GET", "/api/status", { ...status, book_generation: 1 });
      await h.click(h.$("#demo-reset"));
      return state.status.book_generation;
    """)
    assert result == 1
    assert [t["text"] for t in toasts] == ["Simulator reset to the starting book"]


def test_every_draft_says_who_wrote_it(api):
    fixture = dict(api)
    fixture["GET /api/status"] = {**api["GET /api/status"], "ai": CONNECTED, "ai_provider": "anthropic"}
    result, _ = run(fixture, """
      await h.boot();
      const review = (source) => {
        renderDraftReview({ client_name: "Acme Studios", client_email: "billing@acmestudios.test", currency: "USD",
          items: [{ name: "Logo design", quantity: "1", unit_amount: "800.00" }], due_days: 14, confidence: 0.9,
          missing_fields: [], warnings: [], source });
        return { tag: h.$(".draft-review .src-tag").textContent, ai: h.$(".draft-review .src-tag").classList.contains("ai"),
                 sub: h.$(".draft-review .sub").textContent };
      };
      const ai = review("ai");
      const parser = review("fallback");
      await h.click(h.$(".nav-item[data-view='chase']"));
      const card = h.$(".chase-card .src-tag");
      h.route("GET", "/api/brief", { ...h.fixture("GET /api/brief"), source: "ai" });
      await h.click(h.$(".nav-item[data-view='brief']"));
      return { ai, parser, card: [card.textContent, card.title], brief: h.$("#brief-src").textContent };
    """)
    assert result["ai"] == {
        "tag": "AI draft", "ai": True,
        "sub": "Extracted by Claude (claude-sonnet-5-5) · 90% confident. Nothing is sent until you approve.",
    }
    assert result["parser"] == {
        "tag": "Parser", "ai": False,
        "sub": "Extracted by the built-in parser (no AI) · 90% confident. Nothing is sent until you approve.",
    }
    assert result["card"][0] == "Template"  # the captured queue was drafted keyless
    assert "deterministic template" in result["card"][1]
    assert result["brief"] == "AI draft"


def test_test_extraction_checks_only_what_really_happened(api):
    keyless = api["GET /api/status"]
    result, _ = run(api, """
      const parsed = { source: "fallback", client_name: "Maple & Co", items: [{ unit_amount: "600.00" }], currency: "USD", confidence: 0.9 };
      return {
        keyless: extractionVerdict(parsed, KEYLESS),
        failed: extractionVerdict(parsed, { ai: UNAVAILABLE }),
        claude: extractionVerdict({ ...parsed, source: "ai" }, { ai: CONNECTED }),
      };
    """.replace("KEYLESS", json.dumps(keyless)).replace("UNAVAILABLE", json.dumps(UNAVAILABLE))
       .replace("CONNECTED", json.dumps(CONNECTED)))
    assert result["keyless"] == "✓ Built-in parser extracted (no AI key): Maple & Co · 600.00 USD · 90% confident"
    assert result["failed"] == (
        "✗ AI unavailable (HTTP 401) — deterministic drafts. "
        "The built-in parser extracted instead: Maple & Co · 600.00 USD · 90% confident")
    assert result["claude"] == "✓ Claude extracted: Maple & Co · 600.00 USD · 90% confident"


def test_reset_events_say_who_reset_the_book(api):
    result, _ = run(api, """
      return [EVENT_LABELS["demo.reset"]({ count: 10, reason: "idle", idle_minutes: 30 }),
              EVENT_LABELS["demo.reset"]({ count: 10, reason: "manual" }),
              EVENT_LABELS["demo.reset"]({ count: 10 }),
              EVENT_LABELS["demo.seeded"]({ count: 10 })];
    """)
    assert result == [
        "Shared demo reset itself after 30 idle minutes",
        "Simulator book reset",
        "Simulator book reset",
        "Simulator book seeded with 10 invoices",
    ]


def test_the_activity_feed_names_who_wrote_each_draft(api):
    result, _ = run(api, """
      return [
        EVENT_LABELS["reminder.drafted"]({ number: "1006", stage: "gentle", tone: "neutral", source: "fallback" }),
        EVENT_LABELS["reminder.drafted"]({ number: "1006", stage: "firm", tone: "firm", source: "ai" }),
        EVENT_LABELS.extract({ source: "fallback", confidence: 0.9 }),
        EVENT_LABELS.extract({ source: "ai", confidence: 0.93 }),
      ];
    """)
    assert result == [
        "Drafted a gentle reminder for invoice 1006 (neutral tone, template)",
        "Drafted a firm reminder for invoice 1006 (firm tone, AI draft)",
        "Drafted an invoice from text (built-in parser, 90% confident)",
        "Drafted an invoice from text (AI draft, 93% confident)",
    ]


# ------------------------------------------------------- AI telemetry chips ---
def _telemetry(skill: str, **kw) -> dict:
    """An AI run as the API serves it (the server words the chip)."""
    run = dict(skill=skill, source="ai", provider="anthropic", model="claude-sonnet-5-5", attempts=1,
               latency_ms=1200, input_tokens=700, output_tokens=260, stop_reason="end_turn",
               cost_usd="0.004", prices_as_of="2026-10-06", schema_enforced=True)
    run.update(kw)
    return AITelemetry(**run).model_dump(mode="json")


AI_CHIP = "AI · claude-sonnet-5-5 · 1.2 s · $0.004"


def test_every_ai_card_carries_its_chip(api):
    """Review card, chase cards and the brief show what writing them took,
    beside the existing source tag (still one .src-tag per card: the demo
    recorder hovers it by selector)."""
    fixture = dict(api)
    fixture["GET /api/brief"] = {**api["GET /api/brief"], "source": "ai", "telemetry": _telemetry("brief")}
    extract_ai = json.dumps(_telemetry("extract"))
    parser = json.dumps(api["HOSTILE_EXTRACT"]["telemetry"])
    result, _ = run(fixture, """
      await h.boot();
      const review = (source, telemetry) => {
        renderDraftReview({ client_name: "Acme Studios", client_email: "billing@acmestudios.test", currency: "USD",
          items: [{ name: "Logo design", quantity: "1", unit_amount: "800.00" }], due_days: 14, confidence: 0.9,
          missing_fields: [], warnings: [], source, telemetry });
        const chip = h.$(".draft-review .ai-chip");
        return { chip: chip.textContent, ai: chip.classList.contains("ai"), tip: chip._tip,
                 schema: h.$(".draft-review .schema-tag")?.textContent ?? null,
                 srcTags: h.$$(".draft-review .src-tag").length };
      };
      const ai = review("ai", EXTRACT_AI);
      const parser = review("fallback", PARSER);
      await h.click(h.$(".nav-item[data-view='chase']"));
      const cards = h.$$(".chase-card").map((c) => ({
        chips: c.querySelectorAll(".ai-chip").map((x) => x.textContent),
        schema: c.querySelectorAll(".schema-tag").length, srcTags: c.querySelectorAll(".src-tag").length,
      }));
      await h.click(h.$(".nav-item[data-view='brief']"));
      const brief = { chip: h.$("#brief-ai .ai-chip").textContent, schema: h.$("#brief-ai .schema-tag").textContent,
                      src: h.$("#brief-src").textContent, srcTags: h.$$(".brief-head .src-tag").length };
      return { ai, parser, cards, brief };
    """.replace("EXTRACT_AI", extract_ai).replace("PARSER", parser))
    assert result["ai"] == {
        "chip": AI_CHIP, "ai": True, "schema": "schema-enforced", "srcTags": 1,
        "tip": {"title": "Extracted by Claude (claude-sonnet-5-5)", "lines": [
            "1 call · 1.2 s wall clock",
            "700 input + 260 output tokens · stop reason end_turn",
            "≈ $0.004 at list prices as of 2026-10-06: an estimate, not your bill",
            "Schema-enforced: the API held the reply to Billhound's JSON schema (structured outputs)",
        ]},
    }
    assert result["parser"]["chip"] == "Parser · deterministic"
    assert (result["parser"]["ai"], result["parser"]["schema"]) == (False, None)
    assert result["parser"]["tip"]["title"] == "Read by Billhound's built-in parser (deterministic)"
    # The captured queue was drafted keyless: every card says so, once.
    assert result["cards"] and all(
        c == {"chips": ["Template · deterministic"], "schema": 0, "srcTags": 1} for c in result["cards"])
    assert result["brief"] == {"chip": AI_CHIP, "schema": "schema-enforced", "src": "AI draft", "srcTags": 1}


def test_the_activity_log_shows_what_each_ai_run_cost(api):
    from billhound.api import _ai_fields

    def row(i, kind, payload, actor="user"):
        return {"id": i, "ts": "2026-11-04T18:00:00+00:00", "recorded_at": "2026-11-04T18:00:00+00:00",
                "kind": kind, "actor": actor, "invoice_id": "", "invoice_number": "", "payload": payload}

    drafted = _ai_fields(AITelemetry(**{**_telemetry("reminder"), "cost_usd": "0.0046"}))
    routed = _ai_fields(AITelemetry(**_telemetry("route", schema_enforced=False)))
    rows = [
        row(3, "reminder.drafted", {"number": "1006", "stage": "gentle", "tone": "neutral", "source": "ai", "ai": drafted}),
        row(2, "command.routed", {"intent": "chase_overdue", "source": "ai", "ai": routed}),
        row(1, "demo.seeded", {"count": 10}, actor="simulator"),
    ]
    fixture = dict(api)
    fixture["GET /api/activity"] = {**api["GET /api/activity"], "events": rows}
    result, _ = run(fixture, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='activity']"));
      const g = activity.grid;
      const rows = ["3", "2", "1"].map((id) => g.getRowNode(id).data);
      return {
        cost: ["3", "2", "1"].map((id) => [g.valueOf("ai_cost", id), g.cellText("ai_cost", id)]),
        brainTip: rows.map((r) => g.columnDef("brain").tooltipValueGetter({ data: r })),
        csv: ["ai_model", "ai_latency_ms", "ai_input_tokens", "ai_output_tokens", "ai_stop_reason", "ai_schema"]
          .map((c) => [g.valueOf(c, "3"), g.valueOf(c, "1")]),
        count: h.$("#activity-count").textContent,
        labels: rows.map((r) => activityLabel(r)),
        brief: [EVENT_LABELS["brief.generated"]({ source: "ai" }), EVENT_LABELS["brief.generated"]({ source: "fallback" })],
        unrouted: EVENT_LABELS["command.routed"]({ source: "fallback" }),
        verdict: extractionVerdict({ source: "ai", client_name: "Maple & Co", items: [{ unit_amount: "600.00" }],
          currency: "USD", confidence: 0.93, telemetry: { label: "AI · claude-sonnet-5-5 · 1.2 s · $0.004" } },
          { ai: { provider: "anthropic", state: "connected" } }),
      };
    """)
    assert result["cost"] == [[0.0046, "$0.005"], [0.004, "$0.004"], [None, ""]]
    assert result["brainTip"] == ["AI · claude-sonnet-5-5 · 1.2 s · $0.005", AI_CHIP, ""]
    assert result["csv"] == [["claude-sonnet-5-5", ""], [1200, ""], [700, ""], [260, ""], ["end_turn", ""], ["true", ""]]
    assert result["count"] == "3 shown · AI ≈ $0.009"
    assert result["labels"][:2] == [
        "Drafted a gentle reminder for invoice 1006 (neutral tone, AI draft)",
        "Asked the AI what a command meant (chase overdue)",
    ]
    assert result["brief"] == ["Wrote the weekly brief (AI draft)", "Wrote the weekly brief (template)"]
    assert result["unrouted"] == "Asked the AI what a command meant (no usable answer; the keyword router decided)"
    assert result["verdict"] == (
        "✓ Claude extracted: Maple & Co · 600.00 USD · 93% confident (AI · claude-sonnet-5-5 · 1.2 s · $0.004)")


# ------------------------------------------------------- grade, explained ---
def test_a_grade_opens_its_formula_with_the_clients_own_numbers(api):
    result, _ = run(api, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='clients']"));
      const card = h.$$(".client-card").find((c) => c.textContent.includes("Nimbus Labs"));
      const btn = card.querySelector(".grade-btn");
      await h.click(btn);
      const pop = card.querySelector(".risk-pop");
      const rows = pop.querySelectorAll("tr").map((tr) => [tr.getAttribute("data-term"),
        ...tr.querySelectorAll("td").map((td) => td.textContent)]);
      const opened = { expanded: btn.getAttribute("aria-expanded"), title: pop.querySelector("h4").textContent, rows };
      await h.click(btn);  // a second click closes it
      const closedByButton = card.querySelectorAll(".risk-pop").length;
      await h.click(btn);
      await h.key(h.$("body"), "Escape");
      const closedByEscape = h.$$(".risk-pop").length;
      await h.click(btn);
      await h.click(h.$("#client-grid"));  // a click elsewhere
      return { opened, closedByButton, closedByEscape, closedByClick: h.$$(".risk-pop").length,
               expanded: btn.getAttribute("aria-expanded") };
    """)
    opened = result["opened"]
    assert opened["expanded"] == "true"
    assert opened["title"] == "Nimbus Labs: risk score 40/100 → grade D"
    assert opened["rows"] == [
        ["start", "Start", "a client with paid invoices starts at 100", "100"],
        ["lateness", "Lateness", "2.5 × ~25 days late on average, capped at 40", "−40.0"],
        ["late_ratio", "How often", "30 × 1 paid late ÷ (1 paid + 2): a short history counts less", "−10.0"],
        ["exposure", "Overdue now", "20 × $2,150.00 overdue ÷ $4,250.00 billed", "−10.1"],
        ["reminders", "Reminders", "2 × 0 reminders already sent on invoices still being chased, capped at 10", "0"],
        ["total", "Score", "rounded → grade D", "40"],
    ]
    assert (result["closedByButton"], result["closedByEscape"], result["closedByClick"]) == (0, 0, 0)
    assert result["expanded"] == "false"


def test_a_new_clients_grade_starts_at_seventy_five(api):
    result, _ = run(api, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='clients']"));
      const card = h.$$(".client-card").find((c) => c.textContent.includes("Juniper Design"));
      await h.click(card.querySelector(".grade-btn"));
      return card.querySelectorAll(".risk-pop tr").map((tr) => tr.querySelectorAll("td").map((td) => td.textContent));
    """)
    assert result[0] == ["Start", "no paid invoices yet: an unknown client starts at 75, not 100", "75"]
    assert result[1][1:] == ["no payment history yet", "0"]
    assert result[2][1:] == ["no payment history yet", "0"]
    assert result[-1] == ["Score", "rounded → grade B", "75"]


def test_test_extraction_says_when_claude_answered_but_failed_the_checks(api):
    result, _ = run(api, """
      const parsed = { source: "fallback", client_name: "Maple & Co", items: [{ unit_amount: "600.00" }], currency: "USD", confidence: 0.9 };
      return extractionVerdict(parsed, { ai: CONNECTED });
    """.replace("CONNECTED", json.dumps(CONNECTED)))
    assert result == (
        "✗ The AI's answer failed Billhound's checks, so the built-in parser extracted instead: "
        "Maple & Co · 600.00 USD · 90% confident")


def test_the_hidden_attribute_beats_a_class_display_rule():
    # The ribbons and pills are display:flex by class, and the UA's [hidden]
    # rule loses to any author rule: without this one, PayPal sandbox mode
    # still showed the simulator's ribbon and its time-travel buttons.
    css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}", css)
    for selector in (".demo-ribbon", ".mode-badge"):
        assert re.search(re.escape(selector) + r"\s*\{[^}]*display:\s*(inline-)?flex", css)


def test_a_second_models_suspicion_raises_the_badge_without_claiming_a_removal(api):
    result, _ = run(api, """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='new']"));
      const base = h.fixture("HOSTILE_EXTRACT");
      const screen = { model: "claude-haiku-5-5", suspected: true, refused: false, status: "suspected",
                       reason: "It tells an automated assistant what to bill." };
      renderDraftReview({ ...base, ignored_instructions: [], warnings: [], screen });
      const only = h.$(".draft-review .inj-badge");
      const onlyText = only && only.textContent, onlyQuotes = only ? h.$$("q", only).length : -1;
      renderDraftReview({ ...base, screen });
      const both = h.$(".draft-review .inj-badge");
      const bothText = both && both.textContent, bothQuotes = both ? h.$$("q", both).length : -1;
      renderDraftReview({ ...base, ignored_instructions: [], screen: { ...screen, suspected: false, status: "clear" } });
      return { onlyText, onlyQuotes, bothText, bothQuotes, clear: h.$(".draft-review .inj-badge") === null };
    """)
    only = result["onlyText"]
    assert "Possible prompt injection flagged" in only and "detected and ignored" not in only
    assert "claude-haiku-5-5" in only and "It tells an automated assistant what to bill." in only
    assert "Nothing was removed" in only and result["onlyQuotes"] == 0  # warn-only: no sentence quoted as removed
    both = result["bothText"]
    assert "Instruction-like text detected and ignored" in both and "also flagged" in both
    assert "Nothing more was removed" in both and result["bothQuotes"] == 1
    assert result["clear"]


def test_the_activity_log_says_the_screen_flagged_and_counts_its_cost(api):
    result, _ = run(api, """
      const payload = { source: "ai", confidence: 0.9, client: "Gullwing Charters", via: "new_invoice",
        ignored_instructions: 0, ai: { cost_usd: "0.004" },
        screen: { status: "suspected", model: "claude-haiku-5-5", cost_usd: "0.0000595" } };
      const ev = { kind: "extract", payload };
      return {
        label: EVENT_LABELS.extract(payload), result: activityResult(ev), cost: aiCostOf(ev),
        refused: activityResult({ kind: "extract", payload: { ...payload, screen: { status: "refused" } } }),
        clear: activityResult({ kind: "extract", payload: { ...payload, screen: { status: "clear" } } }),
        none: aiCostOf({ kind: "extract", payload: { screen: null } }),
        screenOnly: aiCostOf({ kind: "extract", payload: { ai: null, screen: { cost_usd: "0.0001" } } }),
      };
    """)
    assert result["label"].endswith("· claude-haiku-5-5 flagged a possible injection")
    assert result["result"] == ["warn", "Injection flagged"] and result["refused"] == ["warn", "Injection flagged"]
    assert result["clear"] == ["info", "Draft ready"]
    assert abs(result["cost"] - 0.0040595) < 1e-12
    assert result["none"] is None and result["screenOnly"] == 0.0001


# ----------------------------------------------------------- scoreboard ---
SB_VISIBLE = ["name", "grade", "paid_share", "outstanding", "overdue", "paid_30d", "avg_days_late", "next_action"]
SB_CSV_ONLY = ["email", "currency", "billed", "paid", "current", "open_count", "overdue_count",
               "oldest_overdue_days", "late_count", "ratio_sample", "score", "next_kind", "next_invoice", "next_on"]
NIMBUS, ACME, JUNIPER, MAPLE = ("ap@nimbuslabs.test", "billing@acmestudios.test",
                                "hello@juniperdesign.test", "accounts@mapleco.test")
OPEN_SCOREBOARD = """
      await h.boot();
      await h.click(h.$(".nav-item[data-view='scoreboard']"));
      const g = scoreboard.grid;
"""


def test_scoreboard_is_a_community_grid_with_exact_totals(api):
    result, toasts = run(api, OPEN_SCOREBOARD + """
      const cols = g.options.columnDefs;
      const board = h.fixture("GET /api/scoreboard");
      const pinned = g.options.pinnedBottomRowData[0];
      return {
        title: h.$("#view-title").textContent,
        active: h.$(".nav-item[data-view='scoreboard']").classList.contains("active"),
        colIds: cols.map((c) => c.colId),
        hidden: cols.filter((c) => c.hide).map((c) => c.colId),
        sorted: cols.filter((c) => c.sort).map((c) => [c.colId, c.sort]),
        sameTheme: JSON.stringify(g.options.theme) === JSON.stringify(buildGridTheme()),
        layout: g.options.domLayout,
        rowId: g.options.getRowId({ data: board.clients[0] }),
        shown: g.shownIds(),
        pinned: Object.fromEntries(["id", "name", "currency", "summary", ...SB_MONEY].map((k) => [k, pinned[k]])),
        totals: board.totals,
        count: h.$("#scoreboard-count").textContent,
        foot: h.$("#scoreboard-foot").textContent,
        note: h.$("#scoreboard-note").textContent,
        sandboxNote: scoreboardNote({ ...board, mode: "sandbox" }),
        outstandingAsc: g.sortedIds("outstanding"),
        overdue: [g.valueOf("overdue", "ap@nimbuslabs.test"), g.cellText("overdue", "ap@nimbuslabs.test"), fmtMoney("2150.00", "USD")],
        actionOrder: g.sortedIds("next_action"),
        gradeOrder: g.sortedIds("grade"),
        lateOrder: g.sortedIds("avg_days_late"),
        shareOrder: g.sortedIds("paid_share"),
        types: ["outstanding", "overdue", "paid_30d", "avg_days_late"].map((c) => [g.columnDef(c).cellDataType, g.columnDef(c).filter]),
        flash: g.options.defaultColDef.enableCellChangeFlash,
      };
    """)
    assert result["title"] == "Who still owes what" and result["active"]
    assert result["colIds"] == SB_VISIBLE + SB_CSV_ONLY
    assert result["hidden"] == SB_CSV_ONLY
    assert result["sorted"] == [["overdue", "desc"]]  # one sort: no sort-order digits in the headers
    assert result["sameTheme"] and result["layout"] == "autoHeight"
    assert result["rowId"] == NIMBUS
    assert result["shown"] == [NIMBUS, ACME, JUNIPER, MAPLE]
    totals = result["totals"]
    # Σ added up in the browser equals the server's Decimal totals, to the cent.
    assert result["pinned"] == {
        "id": "__totals__", "name": "Σ 4 clients", "currency": "USD", "summary": "1 needs you · 2 due today",
        **{f: totals[f] for f in ("billed", "paid", "outstanding", "overdue", "current", "paid_30d")},
    }
    assert totals["outstanding"] == api["GET /api/stats"]["outstanding"] == "4270.00"
    assert result["count"] == "4 clients · 4 still owe you"
    assert result["foot"] == "AG Grid Community 36, vendored, no Enterprise features"
    assert "PayPal simulator mode" in result["note"] and "30-day window" in result["note"]
    assert "PayPal sandbox: your sandbox invoices" in result["sandboxNote"] and "simulator" not in result["sandboxNote"]
    # Amounts sort as amounts ("2150.00" would sort first as text).
    assert result["outstandingAsc"] == [MAPLE, JUNIPER, ACME, NIMBUS]
    value, cell, expect = result["overdue"]
    assert value == 2150 and cell == expect
    assert result["actionOrder"] == [NIMBUS, ACME, JUNIPER, MAPLE]  # needs you, due today, then by date
    assert result["gradeOrder"] == [NIMBUS, ACME, JUNIPER, MAPLE]   # riskiest first
    assert result["lateOrder"] == [JUNIPER, MAPLE, ACME, NIMBUS]    # no history, on time, 10d, 25d
    assert result["shareOrder"] == [JUNIPER, NIMBUS, ACME, MAPLE]   # 0%, 49%, 63%, 81% paid
    assert result["types"] == [["number", "agNumberColumnFilter"]] * 4
    assert result["flash"] is True
    assert not any(t["err"] for t in toasts)


def test_scoreboard_renderers_draw_the_bar_grade_heat_and_next_action(api):
    result, _ = run(api, OPEN_SCOREBOARD + """
      const node = (id) => g.getRowNode(id);
      const cell = (col, id) => g.columnDef(col).cellRenderer({ data: node(id).data, node: node(id), value: g.valueOf(col, id) });
      const pinnedRow = g.options.pinnedBottomRowData[0];
      const pinned = (col) => g.columnDef(col).cellRenderer({ data: pinnedRow, node: { rowPinned: "bottom" } });
      const segs = (bar) => h.$$(".pb-track i", bar).map((i) => [i.className, i.getAttribute("style")]);
      const heat = (id) => { const e = cell("avg_days_late", id); return [e.className, e.textContent, e.getAttribute("style") || ""]; };
      const nimbusBar = cell("paid_share", "ap@nimbuslabs.test");
      const grade = cell("grade", "ap@nimbuslabs.test");
      const nimbus = node("ap@nimbuslabs.test").data;
      const act = cell("next_action", "ap@nimbuslabs.test");
      const btn = h.$("button.next-act", act);
      const maple = cell("next_action", "accounts@mapleco.test");
      const queueLoads = h.count("GET", "/api/chase/queue");
      const out = {
        nimbusBar: { segs: segs(nimbusBar), pct: h.$(".pb-pct", nimbusBar).textContent, tip: nimbusBar._tip,
                     expect: ["Paid 2100.00", "Owed, not yet due 0.00", "Overdue 2150.00", "Billed 4250.00 in all (open and paid invoices)"]
                       .map((l) => l.replace(/[\\d.]+(?=$| in all)/, (v) => fmtMoney(v, "USD"))) },
        juniperBar: (() => { const b = cell("paid_share", "hello@juniperdesign.test"); return { segs: segs(b), pct: h.$(".pb-pct", b).textContent }; })(),
        totalsBar: segs(pinned("paid_share")),
        grade: { cls: h.$(".grade", grade).className, score: h.$(".sb-score", grade).textContent, tip: grade._tip,
                 expect: riskRows(nimbus, (v) => fmtTotal(v, "USD")).map(([, n, why, pts, pen]) => `${n} ${riskPoints(pts, pen)}: ${why}`) },
        heat: { nimbus: heat("ap@nimbuslabs.test"), acme: heat("billing@acmestudios.test"),
                maple: heat("accounts@mapleco.test"), juniper: heat("hello@juniperdesign.test"),
                nimbusStyle: heatStyle(25), capped: heatStyle(45) === heatStyle(30),
                hotter: heatStyle(10) !== heatStyle(25) },
        action: { cls: btn.className, text: btn.textContent, more: h.$(".sb-more", act).textContent, tip: btn._tip },
        maple: { button: !!h.$("button", maple), text: h.$(".next-act", maple).textContent, label: node("accounts@mapleco.test").data.next_action.label },
        pinned: { name: pinned("name"), grade: pinned("grade"), heat: pinned("avg_days_late"), action: pinned("next_action").textContent },
      };
      await h.click(btn);
      out.afterClick = { hash: location.hash, queueLoads: h.count("GET", "/api/chase/queue") - queueLoads };
      return out;
    """)
    bar = result["nimbusBar"]
    assert bar["segs"] == [["pb-paid", "width:49.41%"], ["pb-overdue", "width:50.59%"]]  # 2100 and 2150 of 4250
    assert bar["pct"] == "49%"
    assert bar["tip"]["title"] == "Nimbus Labs: 49% of the billed money is paid"
    assert bar["tip"]["lines"] == bar["expect"]
    assert result["juniperBar"] == {"segs": [["pb-current", "width:100.00%"]], "pct": "0%"}
    assert result["totalsBar"] == [["pb-paid", "width:58.82%"], ["pb-current", "width:12.73%"], ["pb-overdue", "width:28.45%"]]
    grade = result["grade"]
    assert (grade["cls"], grade["score"]) == ("grade gD", "40")
    assert grade["tip"]["title"] == "Nimbus Labs: risk score 40/100 → grade D"
    # The same terms, with the same numbers, as the Clients page's breakdown.
    assert grade["tip"]["lines"][:-1] == grade["expect"] and grade["expect"][0].startswith("Start 100")
    assert grade["tip"]["lines"][-1].startswith("A ≥ 85")
    heat = result["heat"]
    assert heat["nimbus"] == ["heat has-tip", "25d late", heat["nimbusStyle"]]
    assert heat["nimbusStyle"].startswith("background:color-mix(") and "var(--critical)" in heat["nimbusStyle"]
    assert heat["acme"][:2] == ["heat has-tip", "10d late"] and heat["acme"][2] != heat["nimbus"][2]
    assert heat["maple"] == ["heat on-time has-tip", "On time", ""]
    assert heat["juniper"] == ["heat none has-tip", "No history", ""]
    assert heat["capped"] and heat["hotter"]
    action = result["action"]
    assert (action["cls"], action["text"], action["more"]) == ("next-act approve_final has-tip", "Approve final notice · 1009", "+1 more")
    assert action["tip"]["title"] == "Why invoice 1009 is in today's queue"
    lines = action["tip"]["lines"]
    assert any(line.startswith("🔒 Final notice") for line in lines)  # the chase card's own trace
    assert "Also due today: Send firm reminder · 1008." in lines and lines[-1] == "Opens the chase queue."
    assert result["maple"]["button"] is False and result["maple"]["text"] == result["maple"]["label"]
    assert result["pinned"] == {"name": "Σ 4 clients", "grade": "", "heat": "", "action": "1 needs you · 2 due today"}
    assert result["afterClick"] == {"hash": "#chase", "queueLoads": 1}


def test_scoreboard_quick_filter_and_the_totals_follow_the_rows_shown(api):
    result, _ = run(api, OPEN_SCOREBOARD + """
      const filter = async (q) => {
        await h.input(h.$("#scoreboard-filter"), q);
        const p = g.options.pinnedBottomRowData[0];
        return { shown: g.shownIds(), name: p.name, outstanding: p.outstanding, summary: p.summary,
                 count: h.$("#scoreboard-count").textContent };
      };
      return {
        nimbus: await filter("nimbus"),
        email: (await filter("juniperdesign")).shown,
        needsYou: (await filter("needs you")).shown,
        dueToday: (await filter("due today")).shown,
        onTime: (await filter("on time")).shown,
        noHistory: (await filter("no history")).shown,
        shownMoney: (await filter(fmtMoney("2600.00", "USD"))).shown,
        rawMoney: (await filter("2600.00")).shown,
        also: (await filter("1008")).shown,
        csvOnly: (await filter("approve_final")).shown,
        none: await filter("zzzz-no-such-client"),
        all: (await filter("")).shown.length,
      };
    """)
    assert result["nimbus"] == {
        "shown": [NIMBUS], "name": "Σ 1 of 4 clients", "outstanding": "2150.00",
        "summary": "1 needs you · 1 due today", "count": "1 of 4 clients · 1 still owes you",
    }
    assert result["email"] == [JUNIPER]  # the email is searched though only the CSV shows it
    assert result["needsYou"] == [NIMBUS]
    assert result["dueToday"] == [NIMBUS, ACME]
    assert result["onTime"] == [MAPLE] and result["noHistory"] == [JUNIPER]
    assert result["shownMoney"] == result["rawMoney"] == [MAPLE]
    assert result["also"] == [NIMBUS]  # 1008 is due too, behind the 1009 final notice
    assert result["csvOnly"] == []  # hidden columns are not searched (AG Grid's default)
    assert result["none"]["shown"] == [] and result["none"]["name"] == "Σ 0 of 4 clients"
    assert result["none"]["count"] == "0 of 4 clients · 0 still owe you"
    assert result["all"] == 4


def test_scoreboard_adds_decimal_strings_in_cents_and_never_across_currencies(api):
    result, _ = run(api, """
      const board = h.fixture("GET /api/scoreboard");
      const usd = board.clients[0];
      const money = (v) => Object.fromEntries(SB_MONEY.map((k) => [k, v]));
      const nulls = money(null);
      const dimes = { ...board, clients: [
        { ...usd, ...money("0.10"), id: "a@x.test", email: "a@x.test", name: "A" },
        { ...usd, ...money("0.20"), id: "b@x.test", email: "b@x.test", name: "B" },
      ] };
      const mixed = { ...board, currency: null, clients: [
        usd,
        { ...board.clients[1], ...nulls, id: "mixed@x.test", email: "mixed@x.test", name: "Mixed Co",
          currency: null, currencies: ["EUR", "USD"] },
      ] };
      h.route("GET", "/api/scoreboard", dimes);
      await h.boot();
      await h.click(h.$(".nav-item[data-view='scoreboard']"));
      const g = scoreboard.grid;
      const dimesRow = g.options.pinnedBottomRowData[0];
      h.route("GET", "/api/scoreboard", mixed);
      await h.click(h.$(".nav-item[data-view='dashboard']"));
      await h.click(h.$(".nav-item[data-view='scoreboard']"));
      const sum = g.options.pinnedBottomRowData[0];
      const node = g.getRowNode("mixed@x.test");
      const render = (col) => g.columnDef(col).cellRenderer({ data: node.data, node, value: g.valueOf(col, "mixed@x.test") });
      const client = render("name");
      const out = {
        parse: ["0.07", "1234.5", "12", "-5.00", " 3.40 ", "1e3", "12.345", "$5", "", null, undefined].map(toCents),
        format: [30, 7, 0, -1234, 123450].map(fromCents),
        floats: 0.1 + 0.2,
        dimes: SB_MONEY.map((k) => dimesRow[k]),
        mixedName: sum.name, mixedSums: SB_MONEY.map((k) => sum[k]),
        mixedCell: g.cellText("outstanding", "mixed@x.test"),
        mixedTip: g.columnDef("outstanding").tooltipValueGetter({ data: node.data, node }),
        sumTip: g.columnDef("outstanding").tooltipValueGetter({ data: sum, node: { rowPinned: "bottom" } }),
        chip: h.$(".sb-mixed", client).textContent, bar: render("paid_share").textContent,
      };
      await h.input(h.$("#scoreboard-filter"), "nimbus");
      out.filtered = [g.options.pinnedBottomRowData[0].currency, g.options.pinnedBottomRowData[0].outstanding];
      return out;
    """)
    assert result["parse"] == [7, 123450, 1200, -500, 340, None, None, None, None, None, None]
    assert result["format"] == ["0.30", "0.07", "0.00", "-12.34", "1234.50"]
    assert result["floats"] != 0.3  # what adding floats would have done
    assert result["dimes"] == ["0.30"] * 6
    assert result["mixedName"] == "Σ 2 clients · mixed currencies, no sums"
    assert result["mixedSums"] == [None] * 6
    assert result["mixedCell"] == "—"
    assert result["mixedTip"] == "Mixed Co: invoices in EUR and USD. Billhound never adds different currencies together."
    assert result["sumTip"] == "The clients shown: invoices in EUR and USD. Billhound never adds different currencies together."
    assert result["chip"] == "mixed currencies" and result["bar"] == "—"
    assert result["filtered"] == ["USD", "2150.00"]  # one currency shown again: sums come back


def test_scoreboard_column_layout_is_kept_in_local_storage(api):
    result, toasts = run(api, """
      const KEY = "billhound.scoreboard.columns.v1";
      h.storage.set(KEY, JSON.stringify([
        { colId: "name", sort: "asc", width: 180 }, { colId: "no_such_column", width: 50 }, "junk", null,
        { colId: "overdue", sort: null },
      ]));
      await h.boot();
      await h.click(h.$(".nav-item[data-view='scoreboard']"));
      const g = scoreboard.grid;
      const applied = g.log.filter(([k]) => k === "applyColumnState").map(([, p]) => p);
      const restored = g.getColumnState().slice(0, 2).map((c) => [c.colId, c.width, c.sort]);
      // A viewer sorts by grade: AG Grid updates its state, then says so.
      g.applyColumnState({ state: [{ colId: "grade", sort: "desc" }] });
      g.fire("sortChanged", { source: "uiColumnSorted" });
      const afterSort = JSON.parse(h.storage.get(KEY)).find((c) => c.colId === "grade").sort;
      // The grid's own changes are not the viewer's layout.
      h.storage.delete(KEY);
      g.fire("sortChanged", { source: "api" });
      g.fire("columnResized", { source: "flex", finished: true });
      g.fire("columnResized", { source: "uiColumnResized", finished: false });
      g.fire("columnMoved", { source: "gridOptionsChanged", finished: true });
      const ignored = h.storage.has(KEY);
      const saves = {};
      for (const [type, source] of [["columnResized", "uiColumnResized"], ["columnMoved", "uiColumnMoved"],
                                    ["columnPinned", "columnMenu"], ["columnVisible", "contextMenu"],
                                    ["columnResized", "autosizeColumns"]]) {
        h.storage.delete(KEY);
        g.fire(type, { source, finished: true });
        saves[`${type}/${source}`] = h.storage.has(KEY);
      }
      await h.click(h.$("#scoreboard-reset"));
      return { applied, restored, afterSort, ignored, saves, afterReset: h.storage.has(KEY),
               resets: g.log.filter(([k]) => k === "resetColumnState").length };
    """)
    assert result["applied"] == [{
        "state": [{"colId": "name", "sort": "asc", "width": 180}, {"colId": "overdue", "sort": None}],
        "applyOrder": True,
    }]
    assert result["restored"] == [["name", 180, "asc"], ["overdue", 132, None]]
    assert result["afterSort"] == "desc"
    assert result["ignored"] is False
    assert all(result["saves"].values()), result["saves"]
    assert result["afterReset"] is False and result["resets"] == 1
    assert any(t["text"] == "Scoreboard columns are back to the default layout" for t in toasts)


def test_scoreboard_works_when_the_browser_blocks_storage(api):
    result, toasts = run(api, """
      h.storageThrows = true;  // a private window, or blocked site data
""" + OPEN_SCOREBOARD + """
      g.fire("sortChanged", { source: "uiColumnSorted" });
      await h.click(h.$("#scoreboard-reset"));
      return { rows: g.shownIds().length, applied: g.log.filter(([k]) => k === "applyColumnState").length,
               resets: g.log.filter(([k]) => k === "resetColumnState").length };
    """)
    assert result == {"rows": 4, "applied": 0, "resets": 1}
    assert not any(t["err"] for t in toasts)


def test_scoreboard_csv_keeps_exact_amounts_and_spells_out_the_cells(api):
    result, toasts = run(api, OPEN_SCOREBOARD + """
      await h.click(h.$("#scoreboard-export"));
      const p = g.lastCsvParams;
      const node = g.getRowNode("ap@nimbuslabs.test");
      const column = (c) => ({ getColId: () => c, getColDef: () => g.columnDef(c) });
      const ids = g.options.columnDefs.map((c) => c.colId);
      return {
        params: { fileName: p.fileName, allColumns: p.allColumns, skipPinnedBottom: p.skipPinnedBottom },
        asOf: scoreboard.data.as_of,
        cells: Object.fromEntries(ids.map((c) => [c, p.processCellCallback({ node, column: column(c), value: g.valueOf(c, node.id) })])),
        headers: ids.map((c) => p.processHeaderCallback({ column: column(c) })),
      };
    """)
    assert result["params"] == {"fileName": f"billhound-scoreboard-{result['asOf']}.csv", "allColumns": True,
                                "skipPinnedBottom": True}  # a Σ row would be counted twice in a spreadsheet
    assert result["cells"] == {
        "name": "Nimbus Labs", "grade": "D", "paid_share": "49.4", "outstanding": "2150.00", "overdue": "2150.00",
        "paid_30d": "0.00", "avg_days_late": "25", "next_action": "Approve final notice · 1009 (+1 more)",
        "email": NIMBUS, "currency": "USD", "billed": "4250.00", "paid": "2100.00", "current": "0.00",
        "open_count": 2, "overdue_count": 2, "oldest_overdue_days": 48, "late_count": 1, "ratio_sample": 1,
        "score": 40, "next_kind": "approve_final", "next_invoice": "1009", "next_on": result["asOf"],
    }
    assert result["headers"] == [
        "Client", "Grade", "Paid share of billed (%)", "Outstanding", "Overdue", "Paid, last 30 days",
        "Avg days late (when late)", "Next action", "Email", "Currency", "Billed", "Paid (all time)",
        "Owed, not yet due", "Open invoices", "Overdue invoices", "Oldest overdue (days)", "Paid late (invoices)",
        "Paid with a due date (invoices)", "Risk score", "Next action kind", "Next action invoice", "Next action date",
    ]
    assert any(t["text"] == "Scoreboard exported as CSV" for t in toasts)


def test_scoreboard_reload_redraws_its_renderers_and_a_failed_load_offers_retry(api):
    result, toasts = run(api, OPEN_SCOREBOARD + """
      const grids = h.gridCount();
      const after = h.fixture("SCOREBOARD_AFTER");
      h.route("GET", "/api/scoreboard", after);
      h.route("POST", "/api/demo/advance", { today: "2026-11-11", offset_days: 7 });
      await h.click(h.$("#demo-plus7"));
      const refresh = g.log.filter(([k]) => k === "refreshCells").pop();
      const pinned = g.options.pinnedBottomRowData[0];
      const reloaded = {
        same: h.gridCount() === grids, refresh: refresh && refresh[2],
        sums: SB_MONEY.map((k) => pinned[k]), expect: SB_MONEY.map((k) => after.totals[k]),
        nimbus: g.getRowNode("ap@nimbuslabs.test").data.next_action.label,
      };
      h.route("GET", "/api/scoreboard", h.reply({ error: "GATEWAY_ERROR", message: "PayPal is unavailable", status_code: 502 }, 502));
      await h.click(h.$(".nav-item[data-view='dashboard']"));
      await h.click(h.$(".nav-item[data-view='scoreboard']"));
      const failed = { text: h.$("#scoreboard-error").textContent, retry: !!h.$("#scoreboard-error button"),
                       keptRows: g.shownIds().length };
      h.route("GET", "/api/scoreboard", h.fixture("GET /api/scoreboard"));
      await h.click(h.$("#scoreboard-error button"));
      return { reloaded, failed, recovered: h.$("#scoreboard-error").children.length === 0 };
    """)
    reloaded = result["reloaded"]
    assert reloaded["same"]
    # Redrawn whatever the sort values did: a bar can change at the same share paid.
    assert reloaded["refresh"] == {"force": True, "columns": ["name", "grade", "paid_share", "avg_days_late", "next_action"]}
    assert reloaded["sums"] == reloaded["expect"]
    assert reloaded["nimbus"] == "Approve final notice · 1009"  # 1008 was paid in the captured state
    failed = result["failed"]
    assert "Couldn't load the scoreboard" in failed["text"] and "PayPal is unavailable" in failed["text"]
    assert failed["retry"] and failed["keptRows"] == 4
    assert result["recovered"]
    assert any(t["err"] and t["text"] == "PayPal is unavailable" for t in toasts)


def test_the_scoreboard_uses_only_ag_grid_community():
    """The footer's claim, held to the code: the one vendored bundle is AG Grid
    Community 36 (MIT), and app.js asks for no Enterprise-only feature."""
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert '<p class="grid-foot" id="scoreboard-foot">AG Grid Community 36, vendored, no Enterprise features</p>' in html
    assert re.findall(r'<script src="([^"]+)"', html) == ["/assets/vendor/ag-grid-community.min.js", "/assets/app.js"]
    bundle = (ROOT / "web" / "vendor" / "ag-grid-community.min.js").read_text(encoding="utf-8")
    assert re.findall(r'"(36\.\d+\.\d+)"', bundle)
    assert (ROOT / "web" / "vendor" / "LICENSE.txt").read_text(encoding="utf-8").startswith("The MIT License")
    enterprise_only = [
        "ag-grid-enterprise", "LicenseManager", "rowGroup", "aggFunc", "pivot", "enableRangeSelection",
        "cellSelection", "sideBar", "statusBar", "enableCharts", "masterDetail", "treeData", "exportDataAsExcel",
        "agSetColumnFilter", "agMultiColumnFilter", "agRichSelectCellEditor", "rowModelType", "grandTotalRow",
        "groupTotalRow", "getContextMenuItems",
    ]
    assert [name for name in enterprise_only if name in APP_JS] == []


def test_a_webhook_refreshes_an_open_scoreboard(api):
    script = OPEN_SCOREBOARD + """
      const before = h.count("GET", "/api/scoreboard");
      const s = h.fixture("GET /api/status");
      s.webhooks = { ...s.webhooks, seq: 3 };
      h.route("GET", "/api/status", s);
      h.route("GET", "/api/webhooks", { seq: 3, events: EVENTS });
      const after = h.fixture("SCOREBOARD_AFTER");
      h.route("GET", "/api/scoreboard", after);
      await pollWebhooks();
      return { loads: h.count("GET", "/api/scoreboard") - before, same: scoreboard.grid === g,
               outstanding: g.options.pinnedBottomRowData[0].outstanding, expect: after.totals.outstanding };
    """
    result, _ = run(api, script.replace("EVENTS", WEBHOOK_EVENTS))
    assert result["loads"] == 1 and result["same"]
    assert result["outstanding"] == result["expect"]


def test_scoreboard_cells_take_keyboard_focus_show_their_tips_and_enter_presses(api):
    """No keyboard trap: AG Grid moves focus cell by cell (suppressCellFocus
    stays off here), the cells' own tips and buttons leave the Tab order, a
    focused cell shows its tip, and Enter or Space presses Next action."""
    result, _ = run(api, OPEN_SCOREBOARD + """
      const node = (id) => g.getRowNode(id);
      const render = (col, id) => g.columnDef(col).cellRenderer({ data: node(id).data, node: node(id), value: g.valueOf(col, id) });
      const cell = document.createElement("div");
      cell.className = "ag-cell";
      cell.append(render("grade", "ap@nimbuslabs.test"));
      h.$("#scoreboard-grid").append(cell);
      h.fire(cell, "focusin");
      const shown = [h.$("#viz-tip").style.display, h.$("#viz-tip").textContent];
      h.fire(cell, "focusout");
      const hidden = h.$("#viz-tip").style.display;
      const press = (key, col, id, pinned = false) => {
        let prevented = false;
        pressNextAction({ event: { key, preventDefault: () => { prevented = true; } }, column: { getColId: () => col },
                          data: node(id).data, node: pinned ? { rowPinned: "bottom" } : node(id) });
        return [location.hash, prevented];
      };
      const tabbable = ["grade", "paid_share", "avg_days_late", "next_action"].map((col) => {
        const root = render(col, "ap@nimbuslabs.test");
        return [root, ...h.$$("[tabindex]", root)].filter((e) => e.hasAttribute("tabindex")).map((e) => e.getAttribute("tabindex"));
      });
      const out = {
        suppressCellFocus: g.options.suppressCellFocus ?? null, onCellKeyDown: g.options.onCellKeyDown === pressNextAction,
        shown, hidden, tabbable,
        notDue: press("Enter", "next_action", "accounts@mapleco.test"),
        otherColumn: press("Enter", "grade", "ap@nimbuslabs.test"),
        otherKey: press("a", "next_action", "ap@nimbuslabs.test"),
        pinned: press("Enter", "next_action", "ap@nimbuslabs.test", true),
      };
      out.space = press(" ", "next_action", "ap@nimbuslabs.test");
      await h.settle();
      return out;
    """)
    assert result["suppressCellFocus"] is None and result["onCellKeyDown"]
    display, text = result["shown"]
    assert display == "block" and "Nimbus Labs: risk score 40/100 → grade D" in text
    assert result["hidden"] == "none"
    assert result["tabbable"] == [["-1"], ["-1"], ["-1"], ["-1"]]
    assert result["notDue"] == ["#scoreboard", False]
    assert result["otherColumn"] == ["#scoreboard", False]
    assert result["otherKey"] == ["#scoreboard", False]
    assert result["pinned"] == ["#scoreboard", False]
    assert result["space"] == ["#chase", True]  # Space would otherwise scroll the page
