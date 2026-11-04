/* Billhound frontend — vanilla JS, no build step. */
/* global agGrid */
"use strict";

// ------------------------------------------------------------- helpers ----
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const fmtMoney = (v, currency = "USD") => {
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  try {
    return new Intl.NumberFormat(undefined, { style: "currency", currency }).format(n);
  } catch {
    // Unknown currency code — never let a formatter break rendering.
    return `${currency} ${n.toFixed(2)}`;
  }
};
const fmtDate = (iso) => {
  if (!iso) return "—";
  const d = new Date(iso + (iso.length === 10 ? "T00:00:00" : ""));
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
};
const escapeHtml = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v; // only ever called with escaped/own markup
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined) continue;
    node.append(c.nodeType ? c : document.createTextNode(c));
  }
  return node;
}

function toast(msg, isErr = false) {
  const t = el("div", { class: "toast" + (isErr ? " err" : "") }, msg);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), isErr ? 6000 : 3400);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const msg = data?.message || data?.detail || `${res.status} ${res.statusText}`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

// --------------------------------------------------------------- state ----
const state = {
  status: null,
  view: "dashboard",
  grid: null,
  invoices: [],
  pendingExtractText: null,
};

const VIEW_TITLES = {
  dashboard: "Dashboard",
  new: "New invoice",
  chase: "Chase",
  clients: "Clients",
  brief: "Weekly brief",
  settings: "Settings",
};

// -------------------------------------------------------------- router ----
function show(view) {
  state.view = view;
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  $$(".nav-item").forEach((n) => n.classList.toggle("active", n.dataset.view === view));
  $("#view-title").textContent = VIEW_TITLES[view] || view;
  location.hash = view;
  LOADERS[view]?.().catch((e) => toast(e.message, true));
}

// ------------------------------------------------------------- status -----
async function loadStatus() {
  const s = await api("/api/status");
  state.status = s;
  const demo = s.mode === "demo";
  $("#mode-badge").classList.toggle("sandbox", !demo);
  $("#mode-text").textContent = demo ? "Demo · simulated PayPal" : "PayPal sandbox";
  $("#demo-ribbon").hidden = !demo;
  $("#demo-today").textContent = fmtDate(s.today);
  $("#foot-mode").textContent = demo
    ? "demo mode — no credentials needed"
    : `sandbox · AI: ${s.ai_provider}`;
  return s;
}

// ------------------------------------------------------------ dashboard ---
async function loadDashboard() {
  const [stats, invoicesRes, events] = await Promise.all([
    api("/api/stats"),
    api("/api/invoices"),
    api("/api/events?limit=8"),
  ]);
  state.invoices = invoicesRes.invoices;
  renderKpis(stats);
  renderAging(stats);
  renderActivity(events.events);
  renderGrid(invoicesRes.invoices);
  updateChaseBadge();
}

function renderKpis(stats) {
  const overdue = Number(stats.overdue_amount) > 0;
  const kpis = [
    { label: "Outstanding", value: fmtMoney(stats.outstanding), foot: `${stats.open_count} open invoice${stats.open_count === 1 ? "" : "s"}` },
    { label: "Overdue", value: fmtMoney(stats.overdue_amount), foot: `${stats.overdue_count} invoice${stats.overdue_count === 1 ? "" : "s"} past due — click to filter`, alert: overdue, onClick: () => setGridFilter("status", "overdue") },
    { label: "Collected · 30 days", value: fmtMoney(stats.collected_30d), foot: "paid in the last month" },
    { label: "Avg days to pay", value: stats.avg_days_to_pay ?? "—", foot: "across settled invoices" },
  ];
  $("#kpis").replaceChildren(
    ...kpis.map((k) =>
      el("div", {
        class: "kpi" + (k.alert ? " alert" : "") + (k.onClick ? " clickable" : ""),
        ...(k.onClick ? { onclick: k.onClick, role: "button", tabindex: "0" } : {}),
      },
        el("div", { class: "k-label" }, k.label),
        el("div", { class: "k-value" }, String(k.value)),
        el("div", { class: "k-foot" }, k.foot))));
}

const AGING_LABELS = { current: "Not yet due", "1-7": "1–7 days", "8-21": "8–21 days", "22-45": "22–45 days", "46+": "46+ days" };

function roundedRightBar(w, h, r) {
  const rr = Math.min(r, w, h / 2);
  return `M0 0 H${w - rr} Q${w} 0 ${w} ${rr} V${h - rr} Q${w} ${h} ${w - rr} ${h} H0 Z`;
}

function renderAging(stats) {
  const entries = Object.entries(stats.aging_buckets);
  const max = Math.max(...entries.map(([, v]) => Number(v)), 1);
  const tip = $("#viz-tip");
  const total = Number(stats.outstanding) || 1;
  const wrap = $("#aging-chart");
  wrap.replaceChildren(
    ...entries.map(([key, val], i) => {
      const amount = Number(val);
      const pctW = amount <= 0 ? 0 : Math.max(2.5, (amount / max) * 100);
      const svg = `
        <svg viewBox="0 0 100 22" preserveAspectRatio="none" aria-hidden="true">
          <line x1="0" y1="0" x2="0" y2="22" stroke="var(--baseline)" stroke-width="0.8"/>
          ${amount > 0 ? `<path d="${roundedRightBar(pctW, 22, 4)}" fill="var(--aging-${i + 1})"></path>` : ""}
        </svg>`;
      const row = el("div", {
        class: "aging-row",
        role: "button",
        tabindex: "0",
        "aria-label": `${AGING_LABELS[key]}: ${fmtMoney(val)} — click to filter the table`,
        onclick: () => setGridFilter("bucket", key),
      },
        el("div", { class: "a-label" }, AGING_LABELS[key] || key),
        el("div", { class: "a-bar", html: svg }),
        el("div", { class: "a-val" }, amount > 0 ? fmtMoney(val) : "·"));
      row.addEventListener("mousemove", (ev) => {
        tip.style.display = "block";
        tip.innerHTML = `<b>${escapeHtml(AGING_LABELS[key] || key)}</b>${fmtMoney(val)} · ${Math.round((amount / total) * 100)}% of outstanding`;
        tip.style.left = Math.min(ev.clientX + 14, innerWidth - 230) + "px";
        tip.style.top = ev.clientY + 14 + "px";
      });
      row.addEventListener("mouseleave", () => (tip.style.display = "none"));
      return row;
    }));
  $("#aging-note").textContent = `Total outstanding ${fmtMoney(stats.outstanding)} · as of ${fmtDate(stats.as_of)}`;
}

const EVENT_LABELS = {
  "invoice.created": (p) => `Invoice ${p.number || p.id} created (${fmtMoney(p.total || 0)})`,
  "invoice.sent": (p) => `Invoice ${p.id} sent`,
  "invoice.cancelled": (p) => `Invoice ${p.id} cancelled`,
  "invoice.payment_recorded": (p) => `Payment recorded on ${p.id} (${fmtMoney(p.amount || 0)})`,
  "reminder.sent": (p) => `Reminder sent for ${p.invoice_id} · ${p.stage} stage (${p.via})`,
  "demo.client_paid": (p) => `Client paid ${p.id} (demo)`,
  "demo.time_travel": (p) => `Time travelled +${p.days} days (demo)`,
  "demo.seeded": (p) => `Demo book seeded with ${p.count} invoices`,
  "demo.reset": () => "Demo reset",
  extract: (p) => `Drafted an invoice from text (${p.source}, ${Math.round((p.confidence || 0) * 100)}% confident)`,
};

function renderActivity(events) {
  const box = $("#activity");
  if (!events.length) {
    box.replaceChildren(el("div", { class: "conf-note" }, "Nothing yet — create an invoice or open the chase queue."));
    return;
  }
  box.replaceChildren(
    ...events.map((e) => {
      const label = (EVENT_LABELS[e.kind] || (() => e.kind))(e.payload || {});
      const when = new Date(e.ts).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
      return el("div", { class: "kv" }, el("span", {}, label), el("b", { style: "color:var(--muted);font-weight:500" }, when));
    }));
}

// ----------------------------------------------------------- invoice grid --
function statusBadge(inv) {
  const s = inv.status;
  if (s === "PAID" || s === "MARKED_AS_PAID") return ["paid", s === "PAID" ? "Paid" : "Marked paid"];
  if (s === "CANCELLED") return ["cancelled", "Cancelled"];
  if (s === "DRAFT") return ["draft", "Draft"];
  if (s === "SCHEDULED") return ["draft", "Scheduled"];
  if (s === "REFUNDED" || s === "PARTIALLY_REFUNDED") return ["draft", "Refunded"];
  if (s === "PARTIALLY_PAID") return ["partial", "Partially paid"];
  if (inv.days_overdue > 0) return ["overdue", `Overdue ${inv.days_overdue}d`];
  return ["open", "Awaiting payment"];
}

function overdueClass(d) {
  if (!d) return "cell-overdue-0";
  if (d <= 7) return "cell-overdue-1";
  if (d <= 21) return "cell-overdue-2";
  return "cell-overdue-3";
}

function actionButton(label, title, handler) {
  return el("button", { class: "btn sm ghost", title, onclick: (e) => { e.stopPropagation(); handler(); } }, label);
}

function gridColumns() {
  const demo = state.status?.mode === "demo";
  return [
    { field: "number", headerName: "Nº", width: 86, pinned: "left", cellClass: "cell-num" },
    { field: "client_name", headerName: "Client", flex: 1.3, minWidth: 150, tooltipField: "client_email" },
    {
      field: "status", headerName: "Status", width: 170,
      cellRenderer: (p) => {
        if (p.node.rowPinned) return "";
        const [cls, label] = statusBadge(p.data);
        return el("span", { class: `badge ${cls}` }, label);
      },
      comparator: (a, b, na, nb) => ((na.data?.days_overdue ?? 0) - (nb.data?.days_overdue ?? 0)),
    },
    { field: "issue_date", headerName: "Issued", width: 112, valueFormatter: (p) => (p.node.rowPinned ? "" : fmtDate(p.value)), cellClass: "cell-num" },
    { field: "due_date", headerName: "Due", width: 112, valueFormatter: (p) => (p.node.rowPinned ? "" : fmtDate(p.value)), cellClass: "cell-num" },
    {
      field: "days_overdue", headerName: "Age", width: 86, type: "numericColumn",
      cellClass: (p) => "cell-num " + overdueClass(p.value),
      valueFormatter: (p) => (p.node.rowPinned ? "" : p.value ? `${p.value}d` : "—"),
    },
    { field: "total", headerName: "Total", width: 110, type: "numericColumn", cellClass: "cell-money", valueFormatter: (p) => (p.value === "" ? "" : fmtMoney(p.value, p.data?.currency || "USD")) },
    { field: "due_amount", headerName: "Due", width: 110, type: "numericColumn", cellClass: "cell-money", valueFormatter: (p) => (p.value === "" ? "" : fmtMoney(p.value, p.data?.currency || "USD")) },
    { field: "reminders_sent", headerName: "🦴", width: 64, type: "numericColumn", headerTooltip: "Reminders sent", valueFormatter: (p) => (p.node.rowPinned ? "" : p.value ? String(p.value) : "·") },
    {
      headerName: "", colId: "actions", width: demo ? 150 : 120, sortable: false, filter: false, pinned: "right",
      cellRenderer: (p) => {
        if (p.node.rowPinned) return "";
        const inv = p.data;
        const box = el("div", { class: "cell-actions" });
        if (inv.status === "DRAFT") {
          box.append(actionButton("Send", "Send this draft invoice", () => sendInvoice(inv.id)));
          box.append(actionButton("✕", "Delete draft", () => deleteDraft(inv.id)));
        } else if (["SENT", "UNPAID", "PAYMENT_PENDING", "PARTIALLY_PAID"].includes(inv.status)) {
          if (inv.days_overdue > 0) box.append(actionButton("Chase", "Open the chase queue", () => show("chase")));
          box.append(actionButton("$", "Record an offline payment for the full balance", () => recordPayment(inv)));
          if (demo) box.append(actionButton("💸", "Demo: the client pays this invoice", () => simulatePay(inv.id)));
        }
        return box;
      },
    },
  ];
}

// AG Grid Theming API (v33+): build the theme from the app's live design
// tokens, so light/dark stays one source of truth (styles.css).
function cssVar(name) {
  return getComputedStyle(document.body).getPropertyValue(name).trim();
}

function buildGridTheme() {
  return agGrid.themeQuartz.withParams({
    fontFamily: cssVar("--font") || "system-ui, sans-serif",
    fontSize: 13,
    backgroundColor: cssVar("--surface"),
    foregroundColor: cssVar("--ink"),
    headerBackgroundColor: cssVar("--surface-2"),
    headerTextColor: cssVar("--ink-2"),
    borderColor: cssVar("--hairline"),
    accentColor: cssVar("--accent"),
    rowHoverColor: "color-mix(in srgb, " + cssVar("--accent") + " 7%, transparent)",
    wrapperBorderRadius: 10,
    rowHeight: 44,
    headerHeight: 40,
  });
}

// External filter: status chips + aging-bucket cross-filter share one state.
const gridFilter = { kind: "all", key: null };

function setGridFilter(kind, key = null) {
  gridFilter.kind = kind;
  gridFilter.key = key;
  $$("#status-chips button").forEach((b) =>
    b.classList.toggle("on", kind === "status" ? b.dataset.chip === key : kind === "all" && b.dataset.chip === "all"));
  if (kind === "bucket") toast(`Filtered to invoices overdue ${AGING_LABELS[key].toLowerCase()} — “All” clears it`);
  state.grid?.onFilterChanged();
}

function bucketFor(inv) {
  const d = inv.days_overdue;
  if (!inv.is_open_ui) return null;
  if (!d) return "current";
  if (d <= 7) return "1-7";
  if (d <= 21) return "8-21";
  if (d <= 45) return "22-45";
  return "46+";
}

function passesGridFilter(inv) {
  const open = ["SENT", "UNPAID", "PAYMENT_PENDING", "PARTIALLY_PAID"].includes(inv.status);
  inv.is_open_ui = open;
  switch (gridFilter.kind) {
    case "all": return true;
    case "status":
      if (gridFilter.key === "open") return open;
      if (gridFilter.key === "overdue") return open && inv.days_overdue > 0;
      if (gridFilter.key === "settled")
        return ["PAID", "MARKED_AS_PAID", "CANCELLED", "REFUNDED", "PARTIALLY_REFUNDED"].includes(inv.status);
      return true;
    case "bucket": return bucketFor(inv) === gridFilter.key;
    default: return true;
  }
}

function updatePinnedTotals() {
  if (!state.grid) return;
  let total = 0, due = 0, n = 0;
  const currencies = new Set();
  state.grid.forEachNodeAfterFilter((node) => {
    if (!node.data) return;
    n += 1;
    total += Number(node.data.total) || 0;
    due += Number(node.data.due_amount) || 0;
    currencies.add(node.data.currency || "USD");
  });
  // A sum across currencies is a lie — show counts only in that case.
  const mixed = currencies.size > 1;
  const row = {
    id: "__totals__", number: "Σ",
    client_name: `${n} invoice${n === 1 ? "" : "s"} shown${mixed ? " (mixed currencies — totals hidden)" : ""}`,
    status: "", issue_date: null, due_date: null, days_overdue: null,
    total: mixed ? "" : total.toFixed(2), due_amount: mixed ? "" : due.toFixed(2),
    currency: mixed ? "" : [...currencies][0] || "USD", reminders_sent: null,
  };
  const prev = state._pinned && JSON.stringify(state._pinned);
  if (prev !== JSON.stringify(row)) {
    state._pinned = row;
    state.grid.setGridOption("pinnedBottomRowData", [row]);
  }
  $("#grid-count").textContent = `${n} shown`;
}

function renderGrid(invoices) {
  if (state.grid) {
    // Diff into transactions so changed rows animate + flash (demo theater).
    const seen = new Set();
    const add = [], update = [], changedIds = [];
    state.grid.forEachNode((node) => node.data && node.data.id !== "__totals__" && seen.add(node.data.id));
    const incoming = new Set(invoices.map((i) => i.id));
    for (const inv of invoices) {
      if (!seen.has(inv.id)) { add.push(inv); continue; }
      const node = state.grid.getRowNode(inv.id);
      const was = node?.data;
      if (was && (was.status !== inv.status || was.due_amount !== inv.due_amount || was.days_overdue !== inv.days_overdue || was.reminders_sent !== inv.reminders_sent)) {
        update.push(inv);
        changedIds.push(inv.id);
      }
    }
    const remove = [...seen].filter((id) => !incoming.has(id)).map((id) => ({ id }));
    state.grid.applyTransaction({ add, update, remove, addIndex: 0 });
    if (changedIds.length) {
      const rowNodes = changedIds.map((id) => state.grid.getRowNode(id)).filter(Boolean);
      state.grid.flashCells({ rowNodes });
    }
    updatePinnedTotals();
    return;
  }

  const gridEl = $("#invoice-grid");
  state.grid = agGrid.createGrid(gridEl, {
    theme: buildGridTheme(),
    rowData: invoices,
    columnDefs: gridColumns(),
    animateRows: true,
    tooltipShowDelay: 350,
    suppressCellFocus: true,
    defaultColDef: { sortable: true, filter: true, resizable: true },
    rowClassRules: { "row-settled": (p) => !p.node.rowPinned && ["PAID", "MARKED_AS_PAID", "CANCELLED"].includes(p.data?.status) },
    getRowId: (p) => p.data.id,
    isExternalFilterPresent: () => gridFilter.kind !== "all",
    doesExternalFilterPass: (node) => (node.data ? passesGridFilter(node.data) : true),
    onModelUpdated: updatePinnedTotals,
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    state.grid.setGridOption("theme", buildGridTheme());
  });
  $("#grid-filter").addEventListener("input", (e) => state.grid.setGridOption("quickFilterText", e.target.value));
  $$("#status-chips button").forEach((b) =>
    b.addEventListener("click", () =>
      setGridFilter(b.dataset.chip === "all" ? "all" : "status", b.dataset.chip === "all" ? null : b.dataset.chip)));
  updatePinnedTotals();
}

async function sendInvoice(id) {
  await api(`/api/invoices/${encodeURIComponent(id)}/send`, { method: "POST" });
  toast("Invoice sent");
  loadDashboard();
}
async function deleteDraft(id) {
  await api(`/api/invoices/${encodeURIComponent(id)}`, { method: "DELETE" });
  toast("Draft deleted");
  loadDashboard();
}
async function recordPayment(inv) {
  if (!confirm(`Record an offline payment of ${fmtMoney(inv.due_amount, inv.currency)} on invoice ${inv.number}?`)) return;
  await api(`/api/invoices/${encodeURIComponent(inv.id)}/record-payment`, { method: "POST", body: {} });
  toast("Payment recorded — invoice settled");
  loadDashboard();
}
async function simulatePay(id) {
  await api("/api/demo/simulate", { method: "POST", body: { invoice_id: id, action: "pay" } });
  toast("💸 Client paid (demo)");
  loadDashboard();
}

async function updateChaseBadge() {
  try {
    // /count is side-effect free (never drafts), so the badge is safe to poll.
    const { count } = await api("/api/chase/count");
    const badge = $("#chase-count");
    badge.hidden = count === 0;
    badge.textContent = count;
  } catch { /* non-fatal */ }
}

// ---------------------------------------------------------- new invoice ---
const HINTS = [
  "Logo design for Acme Studios — $800, net 14, billing@acmestudios.test",
  "Nimbus Labs: 12 hours of API consulting at $95/hr, due end of month, ap@nimbuslabs.test",
  "Paste a whole client email thread and let Billhound find the details",
];

function initExtractView() {
  $("#extract-hints").replaceChildren(
    ...HINTS.map((h) => el("span", { class: "hint", onclick: () => { $("#extract-text").value = h.startsWith("Paste") ? "" : h; } }, h)));
  $("#extract-go").addEventListener("click", runExtract);
}

async function runExtract() {
  const text = $("#extract-text").value.trim();
  if (!text) { toast("Describe the work or paste an email first", true); return; }
  $("#extract-go").disabled = true;
  $("#extract-status").textContent = "Reading…";
  try {
    const r = await api("/api/invoices/extract", { method: "POST", body: { text } });
    $("#extract-status").textContent = "";
    renderDraftReview(r);
  } catch (e) {
    $("#extract-status").textContent = "";
    toast(e.message, true);
  } finally {
    $("#extract-go").disabled = false;
  }
}

function renderDraftReview(x) {
  const zone = $("#draft-review");
  const conf = Math.round((x.confidence || 0) * 100);
  const items = (x.items?.length ? x.items : [{ name: "", quantity: "1", unit_amount: "0.00" }]).map((i) => ({ ...i }));

  const itemRow = (it, idx) =>
    el("tr", {},
      el("td", {}, el("input", { type: "text", value: it.name, placeholder: "What you did", oninput: (e) => (items[idx].name = e.target.value) })),
      el("td", { class: "it-qty", style: "width:84px" }, el("input", { type: "text", value: it.quantity, oninput: (e) => { items[idx].quantity = e.target.value; recompute(); } })),
      el("td", { class: "it-amount", style: "width:120px" }, el("input", { type: "text", value: it.unit_amount, oninput: (e) => { items[idx].unit_amount = e.target.value; recompute(); } })),
      el("td", { style: "width:36px" }, el("button", { class: "btn sm ghost", title: "Remove line", onclick: () => { syncHeaderEdits(); items.splice(idx, 1); redraw(); } }, "✕")));

  let fields = {};
  const syncHeaderEdits = () => {
    // Keep typed corrections across redraws (adding/removing a line must
    // never revert the client name, email, currency or due terms).
    if (!fields.client_name) return;
    x.client_name = fields.client_name.value;
    x.client_email = fields.client_email.value;
    x.currency = fields.currency.value;
    x._due_raw = fields.due.value;
  };
  const redraw = () => {
    const missing = new Set(x.missing_fields || []);
    const card = el("div", { class: "card draft-review" },
      el("h3", {}, "Review the draft"),
      el("p", { class: "sub" },
        `Extracted by ${x.source === "ai" ? "AI" : "the deterministic fallback"} · ${conf}% confident. Nothing is sent until you approve.`),
      el("div", { class: "draft-fields" },
        el("label", { class: "fld" }, "Client name",
          fields.client_name = el("input", { type: "text", value: x.client_name || "", style: missing.has("client_name") ? "border-color:var(--serious)" : "" })),
        el("label", { class: "fld" }, "Client email (PayPal sends the invoice here)",
          fields.client_email = el("input", { type: "email", value: x.client_email || "", placeholder: "required", style: missing.has("client_email") ? "border-color:var(--serious)" : "" })),
        el("label", { class: "fld" }, "Currency",
          fields.currency = el("input", { type: "text", value: x.currency || "USD", style: "width:90px" })),
        el("label", { class: "fld" }, "Due",
          fields.due = el("input", { type: "text", value: x._due_raw ?? (x.due_date ? x.due_date : `net ${x.due_days ?? 30}`), title: "e.g. 'net 14' or a date 2026-12-01" }))),
      el("table", { class: "items-table" },
        el("thead", {}, el("tr", {}, el("th", {}, "Line item"), el("th", {}, "Qty"), el("th", {}, "Unit price"), el("th", {}, ""))),
        el("tbody", {}, ...items.map(itemRow))),
      el("button", { class: "btn sm ghost", onclick: () => { syncHeaderEdits(); items.push({ name: "", quantity: "1", unit_amount: "0.00" }); redraw(); } }, "+ Add line"),
      el("div", { class: "chase-actions" },
        el("span", { class: "draft-total", id: "draft-total" }),
        el("span", { style: "flex:1" }),
        el("button", { class: "btn", onclick: (e) => submitGuarded(e, false) }, "Save as draft"),
        el("button", { class: "btn primary", onclick: (e) => submitGuarded(e, true) }, "Create & send via PayPal")),
      (x.warnings || []).length
        ? el("ul", { class: "warn-list" }, ...x.warnings.map((w) => el("li", {}, w)))
        : null,
      x.note ? el("p", { class: "conf-note", style: "margin-top:10px" }, `Note to client: ${x.note}`) : null);
    zone.replaceChildren(card);
    recompute();
  };

  const recompute = () => {
    const total = items.reduce((s, i) => s + (Number(i.quantity) || 0) * (Number(i.unit_amount) || 0), 0);
    const elTotal = $("#draft-total");
    if (elTotal) elTotal.textContent = `Total ${fmtMoney(total, fields.currency?.value || "USD")}`;
  };

  async function submitGuarded(e, send) {
    // One invoice per click: a double-click must never email a client twice.
    const btn = e.target;
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      await submitDraft(send);
    } catch (err) {
      toast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  async function submitDraft(send) {
    const dueRaw = fields.due.value.trim();
    const draft = {
      client_name: fields.client_name.value.trim(),
      client_email: fields.client_email.value.trim(),
      currency: (fields.currency.value.trim() || "USD").toUpperCase(),
      items: items.filter((i) => i.name.trim()),
      note: x.note || "",
    };
    const dateMatch = dueRaw.match(/^\d{4}-\d{2}-\d{2}$/);
    const netMatch = dueRaw.match(/net\s*(\d+)/i) || dueRaw.match(/^(\d+)$/);
    if (dateMatch) draft.due_date = dueRaw;
    else if (netMatch) draft.term_days = Number(netMatch[1]);
    if (!draft.client_name) return toast("Client name is required", true);
    if (!draft.client_email) return toast("Client email is required — PayPal needs somewhere to send the invoice", true);
    if (!draft.items.length) return toast("Add at least one line item", true);
    const inv = await api("/api/invoices", { method: "POST", body: { draft, send } });
    toast(send ? `Invoice ${inv.number} sent to ${inv.client_email}` : `Draft ${inv.number} saved`);
    zone.replaceChildren();
    $("#extract-text").value = "";
    show("dashboard");
  }

  redraw();
}

// ---------------------------------------------------------------- chase ---
async function loadChase() {
  $("#chase-status").textContent = "Drafting reminders…";
  const q = await api("/api/chase/queue");
  $("#chase-status").textContent = q.queue.length
    ? `${q.queue.length} invoice${q.queue.length === 1 ? "" : "s"} need chasing`
    : "";
  $$("#tone-seg button").forEach((b) => b.classList.toggle("on", b.dataset.tone === q.tone));
  $("#autopilot-toggle").checked = q.autopilot;
  $("#autopilot-run").hidden = !q.autopilot || !q.queue.length;

  const list = $("#chase-list");
  if (!q.queue.length) {
    list.replaceChildren(
      el("div", { class: "empty" },
        el("div", { class: "e-pup" }, "🐕"),
        el("b", {}, "Nothing to chase"),
        "Every invoice is either current or settled. Good dog."));
    updateChaseBadge();
    return;
  }

  list.replaceChildren(...q.queue.map(renderChaseCard));
  updateChaseBadge();
}

function renderChaseCard({ reminder, invoice, stage, reason }) {
  let subjectInput, noteArea;
  const card = el("div", { class: "card chase-card" },
    el("div", { class: "chase-meta" },
      el("div", { class: "cm-client" }, invoice.client_name),
      el("div", { class: "cm-amount" }, fmtMoney(invoice.due_amount, invoice.currency)),
      el("div", { class: "cm-line" }, `Invoice ${invoice.number} · ${invoice.days_overdue} days overdue`),
      el("div", { class: "cm-line" }, el("span", { class: `stage-chip ${stage}` }, stage), el("span", {}, `due ${fmtDate(invoice.due_date)}`)),
      el("div", { class: "cm-line", style: "margin-top:10px" }, reason)),
    el("div", { class: "chase-body" },
      el("div", { class: "cb-subject" }, (subjectInput = el("input", { type: "text", value: reminder.subject }))),
      (noteArea = el("textarea", { rows: 5 }, reminder.note)),
      el("div", { class: "cb-rationale" },
        el("span", { class: "src-tag" }, reminder.source === "ai" ? "AI draft" : "Template"),
        el("span", {}, reminder.rationale || "Drafted under the escalation policy.")),
      el("div", { class: "chase-actions" },
        el("button", {
          class: "btn primary",
          onclick: async (e) => {
            e.target.disabled = true;
            try {
              await api(`/api/chase/${reminder.id}/approve`, {
                method: "POST",
                body: { subject: subjectInput.value, note: noteArea.value },
              });
              toast(`Reminder sent to ${invoice.client_name} via PayPal`);
              loadChase();
            } catch (err) {
              toast(err.message, true);
            } finally { e.target.disabled = false; }
          },
        }, "Approve & send"),
        el("button", {
          class: "btn",
          onclick: async () => {
            try {
              // Redraft ≠ skip: it discards the draft without snoozing, so the
              // queue reload immediately writes a fresh one in the current tone.
              await api(`/api/chase/${reminder.id}/redraft`, { method: "POST" });
              toast("Redrafting…");
              loadChase();
            } catch (err) { toast(err.message, true); }
          },
          title: "Discard this draft and write a fresh one with the current tone",
        }, "Redraft"),
        el("button", {
          class: "btn ghost",
          onclick: async () => {
            try {
              const r = await api(`/api/chase/${reminder.id}/dismiss`, { method: "POST" });
              toast(`Skipped — Billhound stays quiet on this invoice for ${r.snoozed_days} days`);
              loadChase();
            } catch (err) { toast(err.message, true); }
          },
        }, "Skip"))));
  return card;
}

function initChaseControls() {
  $$("#tone-seg button").forEach((b) =>
    b.addEventListener("click", async () => {
      await api("/api/settings", { method: "POST", body: { tone: b.dataset.tone } });
      toast(`Tone set to ${b.dataset.tone}. Use “Redraft” to rewrite pending reminders.`);
      loadChase();
    }));
  $("#autopilot-toggle").addEventListener("change", async (e) => {
    await api("/api/settings", { method: "POST", body: { autopilot: e.target.checked } });
    toast(e.target.checked
      ? "Autopilot ON — drafted reminders go out without approval"
      : "Autopilot off — you approve every reminder");
    loadChase();
  });
  $("#autopilot-run").addEventListener("click", async () => {
    const r = await api("/api/chase/run", { method: "POST" });
    let msg = `Autopilot sent ${r.sent} reminder${r.sent === 1 ? "" : "s"}`;
    if (r.skipped_final) msg += ` — ${r.skipped_final} final notice${r.skipped_final === 1 ? "" : "s"} left for your approval`;
    toast(msg);
    loadChase();
  });
}

// -------------------------------------------------------------- clients ---
async function loadClients() {
  const { clients } = await api("/api/clients");
  const grid = $("#client-grid");
  if (!clients.length) {
    grid.replaceChildren(el("div", { class: "empty" }, el("div", { class: "e-pup" }, "🐕"), el("b", {}, "No clients yet"), "Create your first invoice and they'll show up here."));
    return;
  }
  const gradeColor = { A: "var(--good)", B: "var(--accent)", C: "var(--warning)", D: "var(--serious)", F: "var(--critical)" };
  grid.replaceChildren(
    ...clients.map((c) =>
      el("div", { class: "card client-card" },
        el("div", { class: "cc-head" },
          el("span", { class: `grade g${c.grade}`, title: `Payment risk score ${c.score}/100` }, c.grade),
          el("div", {},
            el("div", { class: "cc-name" }, c.name),
            el("div", { class: "cc-email" }, c.email))),
        el("div", { class: "cc-stats" },
          el("div", {}, el("span", {}, "Outstanding "), el("b", {}, fmtMoney(c.outstanding))),
          el("div", {}, el("span", {}, "Invoices "), el("b", {}, `${c.paid_count}/${c.invoice_count} paid`)),
          el("div", {}, el("span", {}, "Avg days to pay "), el("b", {}, c.avg_days_to_pay ?? "—")),
          el("div", {}, el("span", {}, "Pays late "), el("b", {}, `${Math.round(c.late_ratio * 100)}%${c.avg_days_late ? ` · ~${c.avg_days_late}d late` : ""}`))),
        el("div", { class: "scorebar", title: `Risk score ${c.score}/100 — transparent formula, see README` },
          el("i", { style: `width:${c.score}%;background:${gradeColor[c.grade]}` })))));
}

// ---------------------------------------------------------------- brief ---
function miniMarkdown(md) {
  const esc = escapeHtml(md);
  return esc
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/^## (.*)$/gm, "<h3>$1</h3>")
    .replace(/^\- (.*)$/gm, "<li>$1</li>")
    .replace(/(<li>[\s\S]*?<\/li>)(?!\s*<li>)/g, "<ul>$1</ul>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/\n{2,}/g, "<br/>");
}

async function loadBrief(force = false) {
  $("#brief-headline").textContent = "Fetching your brief…";
  const b = await api(`/api/brief${force ? "?force=true" : ""}`);
  $("#brief-headline").textContent = b.headline;
  $("#brief-src").textContent = b.source === "ai" ? "AI" : "Template";
  $("#brief-body").innerHTML = miniMarkdown(b.brief_markdown);
  $("#brief-actions").replaceChildren(
    ...(b.actions || []).map((a) => el("div", { class: "ba-item" }, a)));
}

// ------------------------------------------------------------- settings ---
async function loadSettings() {
  const s = await loadStatus();
  $("#conn-info").replaceChildren(
    el("div", { class: "kv" }, el("span", {}, "Mode"), el("b", { class: s.mode === "sandbox" ? "ok" : "" }, s.mode === "demo" ? "Demo (simulated PayPal)" : "PayPal sandbox")),
    el("div", { class: "kv" }, el("span", {}, "AI brain"), el("b", { class: s.ai_provider !== "deterministic" ? "ok" : "" }, s.ai_provider + (s.ai_model ? ` · ${s.ai_model}` : ""))),
    el("div", { class: "kv" }, el("span", {}, "App date"), el("b", {}, fmtDate(s.today) + (s.clock_offset_days ? ` (+${s.clock_offset_days}d travelled)` : ""))),
    el("div", { class: "kv" }, el("span", {}, "Version"), el("b", {}, s.version)));
  $("#set-tone").textContent = s.tone;
  $("#set-autopilot").textContent = s.autopilot ? "on" : "off";
}

// -------------------------------------------------------------- command ---
async function runCommand() {
  const input = $("#command-input");
  const text = input.value.trim();
  if (!text) return;
  $("#command-go").disabled = true;
  try {
    const r = await api("/api/command", { method: "POST", body: { text } });
    if (r.intent === "create_invoice" && r.extract) {
      show("new");
      $("#extract-text").value = text;
      renderDraftReview(r.extract);
    } else if (r.intent === "chase_overdue") {
      show("chase");
    } else if (r.intent === "show_status" && r.stats) {
      toast(`Outstanding ${fmtMoney(r.stats.outstanding)} · overdue ${fmtMoney(r.stats.overdue_amount)} across ${r.stats.overdue_count}`);
    } else {
      toast(r.reply || "Didn't catch that — try “invoice <client> $<amount> for <work>”");
    }
    input.value = "";
  } finally {
    $("#command-go").disabled = false;
  }
}

// ----------------------------------------------------------- demo ribbon --
function initDemoRibbon() {
  const advance = async (days) => {
    const r = await api("/api/demo/advance", { method: "POST", body: { days } });
    toast(`⏩ Travelled to ${fmtDate(r.today)}`);
    await loadStatus();
    LOADERS[state.view]?.();
  };
  $("#demo-plus1").addEventListener("click", () => advance(1).catch((e) => toast(e.message, true)));
  $("#demo-plus7").addEventListener("click", () => advance(7).catch((e) => toast(e.message, true)));
  $("#demo-reset").addEventListener("click", async () => {
    if (!confirm("Reset the demo book to its starting state?")) return;
    await api("/api/demo/reset", { method: "POST" });
    toast("Demo reset");
    await loadStatus();
    LOADERS[state.view]?.();
  });
}

// ----------------------------------------------------------------- boot ---
const LOADERS = {
  dashboard: loadDashboard,
  chase: loadChase,
  clients: loadClients,
  brief: () => loadBrief(false),
  settings: loadSettings,
  new: async () => {},
};

async function boot() {
  $$(".nav-item").forEach((n) => n.addEventListener("click", () => show(n.dataset.view)));
  $("#command-go").addEventListener("click", () => runCommand().catch((e) => toast(e.message, true)));
  $("#command-input").addEventListener("keydown", (e) => { if (e.key === "Enter") runCommand().catch((err) => toast(err.message, true)); });
  $("#brief-refresh").addEventListener("click", () => loadBrief(true).catch((e) => toast(e.message, true)));
  $("#test-conn").addEventListener("click", async () => {
    const out = $("#test-result");
    out.textContent = "Checking…";
    const t0 = performance.now();
    try {
      await api("/api/stats");
      out.textContent = `✓ Live round-trip through the ${state.status?.mode === "demo" ? "simulator" : "PayPal sandbox"} in ${Math.round(performance.now() - t0)}ms`;
    } catch (e) {
      out.textContent = `✗ ${e.message}`;
    }
  });
  $("#test-ai").addEventListener("click", async () => {
    const out = $("#test-result");
    out.textContent = "Extracting a sample sentence…";
    try {
      const r = await api("/api/invoices/extract", {
        method: "POST",
        body: { text: "Invoice Maple & Co $600 for the monthly design retainer, net 30, accounts@mapleco.test" },
      });
      out.textContent = `✓ ${r.source === "ai" ? "AI" : "Rule-based fallback"} extracted: ${r.client_name} · ${r.items?.[0]?.unit_amount ?? "?"} ${r.currency} · ${Math.round(r.confidence * 100)}% confident`;
    } catch (e) {
      out.textContent = `✗ ${e.message}`;
    }
  });
  initExtractView();
  initChaseControls();
  initDemoRibbon();
  window.addEventListener("hashchange", () => {
    const v = (location.hash || "#dashboard").slice(1);
    if (VIEW_TITLES[v] && v !== state.view) show(v);
  });
  await loadStatus().catch((e) => toast(e.message, true));
  const initial = (location.hash || "#dashboard").slice(1);
  show(VIEW_TITLES[initial] ? initial : "dashboard");
}

document.addEventListener("DOMContentLoaded", boot);
