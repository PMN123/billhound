"use strict";
/*
 * Runs web/app.js under Node for tests/test_frontend.py. No browser and no
 * npm packages: a small DOM (an HTML parser for web/index.html, selectors,
 * bubbling events), a stand-in for the AG Grid API, a localStorage stub, and
 * a stubbed fetch that answers from real API responses the Python side
 * captured.
 *
 * stdin:  {"fixture": {"GET /api/status": <json body>, ...}, "script": "<async JS>"}
 * stdout: {"result": ..., "error": null | "<stack>", "unhandled": [...], "toasts": [...]}
 *
 * The script runs inside the page, so it can call app.js functions and read
 * its state directly; `h` (below) drives the page.
 */
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const ROOT = path.resolve(__dirname, "..", "..");
const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);
const FORM_CONTROLS = new Set(["BUTTON", "INPUT", "SELECT", "TEXTAREA"]);

// ------------------------------------------------------------------ DOM ---
class Text {
  constructor(data) { this.nodeType = 3; this.data = String(data); this.parentNode = null; }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v); }
  remove() { if (this.parentNode) this.parentNode._detach(this); }
}

class Event {
  constructor(type, init = {}) {
    Object.assign(this, { bubbles: true, key: undefined, repeat: false, isComposing: false }, init);
    this.type = type;
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
    this._stopped = false;
  }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this._stopped = true; }
}

class EventTargetish {
  constructor() { this._listeners = {}; }
  addEventListener(type, fn) { (this._listeners[type] ||= []).push(fn); }
  removeEventListener(type, fn) { this._listeners[type] = (this._listeners[type] || []).filter((f) => f !== fn); }
  dispatchEvent(evt) {
    evt.target = this;
    const route = [];
    for (let n = this; n; n = n.parentNode) route.push(n);
    for (const node of route) {
      evt.currentTarget = node;
      for (const fn of [...(node._listeners[evt.type] || [])]) fn.call(node, evt);
      if (evt._stopped || !evt.bubbles) break;
    }
    evt.currentTarget = null;
    return !evt.defaultPrevented;
  }
}

class Element extends EventTargetish {
  constructor(doc, tag) {
    super();
    this.nodeType = 1;
    this.ownerDocument = doc;
    this.tagName = tag.toUpperCase();
    this.attrs = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.style = {};
    this._value = undefined;
    this._checked = undefined;
  }
  getAttribute(n) { const k = n.toLowerCase(); return this.attrs.has(k) ? this.attrs.get(k) : null; }
  setAttribute(n, v) { this.attrs.set(n.toLowerCase(), String(v)); }
  removeAttribute(n) { this.attrs.delete(n.toLowerCase()); }
  hasAttribute(n) { return this.attrs.has(n.toLowerCase()); }
  toggleAttribute(n, on) { if (on) this.setAttribute(n, ""); else this.removeAttribute(n); }
  get id() { return this.getAttribute("id") || ""; }
  get className() { return this.getAttribute("class") || ""; }
  set className(v) { this.setAttribute("class", v); }
  get classList() {
    const el = this;
    const list = () => el.className.split(/\s+/).filter(Boolean);
    const set = (names) => el.setAttribute("class", names.join(" "));
    return {
      contains: (c) => list().includes(c),
      add: (...cs) => set([...new Set([...list(), ...cs])]),
      remove: (...cs) => set(list().filter((x) => !cs.includes(x))),
      toggle(c, force) {
        const on = force === undefined ? !list().includes(c) : !!force;
        if (on) this.add(c); else this.remove(c);
        return on;
      },
    };
  }
  get dataset() {
    return new Proxy({}, { get: (_, k) => this.getAttribute("data-" + String(k).replace(/[A-Z]/g, (c) => "-" + c.toLowerCase())) ?? undefined });
  }
  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(v) { this.toggleAttribute("hidden", v); }
  get disabled() { return FORM_CONTROLS.has(this.tagName) && this.hasAttribute("disabled"); }
  set disabled(v) { this.toggleAttribute("disabled", v); }
  get readOnly() { return this.hasAttribute("readonly"); }
  set readOnly(v) { this.toggleAttribute("readonly", v); }
  get type() { return this.getAttribute("type") || (this.tagName === "BUTTON" ? "submit" : this.tagName === "INPUT" ? "text" : ""); }
  get title() { return this.getAttribute("title") || ""; }
  get value() {
    if (this._value !== undefined) return this._value;
    return this.tagName === "TEXTAREA" ? this.textContent : this.getAttribute("value") ?? "";
  }
  set value(v) { this._value = String(v); }
  get checked() { return this._checked ?? this.hasAttribute("checked"); }
  set checked(v) { this._checked = !!v; }
  get children() { return this.childNodes.filter((n) => n.nodeType === 1); }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
  set textContent(v) { this.replaceChildren(); if (v !== "" && v != null) this.append(String(v)); }
  set innerHTML(html) { this.replaceChildren(...parseHTML(this.ownerDocument, String(html))); }
  _detach(n) { const i = this.childNodes.indexOf(n); if (i >= 0) this.childNodes.splice(i, 1); n.parentNode = null; }
  append(...nodes) {
    for (let n of nodes) {
      if (!(n instanceof Element || n instanceof Text)) n = new Text(n);
      if (n.parentNode) n.parentNode._detach(n);
      n.parentNode = this;
      this.childNodes.push(n);
    }
  }
  appendChild(n) { this.append(n); return n; }
  replaceChildren(...nodes) { for (const c of [...this.childNodes]) this._detach(c); this.append(...nodes); }
  remove() { if (this.parentNode) this.parentNode._detach(this); }
  contains(n) { for (let x = n; x; x = x.parentNode) if (x === this) return true; return false; }
  querySelectorAll(sel) {
    const groups = parseSelector(sel);
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (groups.some((g) => matchFrom(c, g, g.length - 1))) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  matches(sel) { return parseSelector(sel).some((g) => matchFrom(this, g, g.length - 1)); }
  closest(sel) { for (let x = this; x && x.nodeType === 1; x = x.parentNode) if (x.matches(sel)) return x; return null; }
  focus() { this.ownerDocument.activeElement = this; }
  blur() { if (this.ownerDocument.activeElement === this) this.ownerDocument.activeElement = null; }
  click() {
    if (this.disabled) return; // browsers never dispatch clicks to disabled controls
    if (this.tagName === "INPUT" && this.type === "checkbox") {
      this.checked = !this.checked;
      this.dispatchEvent(new Event("click"));
      this.dispatchEvent(new Event("input"));
      this.dispatchEvent(new Event("change"));
      return;
    }
    this.dispatchEvent(new Event("click"));
  }
}

class Document extends EventTargetish {
  constructor() {
    super();
    this.nodeType = 9;
    this.parentNode = null;
    this.activeElement = null;
    this.documentElement = null;
  }
  get body() { return this.querySelector("body"); }
  createElement(tag) { return new Element(this, tag); }
  createTextNode(t) { return new Text(t); }
  querySelectorAll(sel) {
    const root = this.documentElement;
    return root.matches(sel) ? [root, ...root.querySelectorAll(sel)] : root.querySelectorAll(sel);
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

// Selectors: tag, #id, .class, [attr], [attr=value] with descendant and child
// combinators and comma groups; all that app.js and these tests use.
function parseSelector(sel) {
  return sel.split(",").map((group) => {
    const parts = [];
    let comb = " ";
    for (const tok of group.trim().replace(/\s*>\s*/g, " > ").split(/\s+/)) {
      if (tok === ">") { comb = ">"; continue; }
      const m = tok.match(/^([a-zA-Z][\w-]*|\*)?((?:#[\w-]+|\.[\w-]+|\[[^\]]+\])*)$/);
      if (!m) throw new Error(`harness: unsupported selector ${JSON.stringify(sel)}`);
      const simple = { tag: m[1] && m[1] !== "*" ? m[1].toUpperCase() : null, ids: [], classes: [], attrs: [] };
      for (const p of m[2].matchAll(/#([\w-]+)|\.([\w-]+)|\[\s*([\w-]+)\s*(?:=\s*("[^"]*"|'[^']*'|[^\]\s]+))?\s*\]/g)) {
        if (p[1]) simple.ids.push(p[1]);
        else if (p[2]) simple.classes.push(p[2]);
        else simple.attrs.push([p[3], p[4] === undefined ? null : p[4].replace(/^["']|["']$/g, "")]);
      }
      parts.push({ simple, comb });
      comb = " ";
    }
    return parts;
  });
}

function matchSimple(el, s) {
  if (s.tag && el.tagName !== s.tag) return false;
  if (s.ids.some((id) => el.id !== id)) return false;
  if (s.classes.some((c) => !el.classList.contains(c))) return false;
  return s.attrs.every(([n, v]) => (v === null ? el.hasAttribute(n) : el.getAttribute(n) === v));
}

function matchFrom(el, parts, i) {
  if (!matchSimple(el, parts[i].simple)) return false;
  if (i === 0) return true;
  let p = el.parentNode;
  if (parts[i].comb === ">") return !!p && p.nodeType === 1 && matchFrom(p, parts, i - 1);
  for (; p && p.nodeType === 1; p = p.parentNode) if (matchFrom(p, parts, i - 1)) return true;
  return false;
}

// HTML: enough for web/index.html and the markup app.js builds with innerHTML.
function decode(s) {
  return s.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|#39|apos|nbsp);/gi, (_, e) => {
    const named = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " }[e.toLowerCase()];
    if (named) return named;
    return String.fromCodePoint(e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10));
  });
}

function parseHTML(doc, html) {
  const top = doc.createElement("template");
  const stack = [top];
  const tagRe = /<([a-zA-Z][\w:-]*)((?:\s+[^\s=/>"']+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>"']+))?)*)\s*(\/?)>/y;
  let i = 0;
  while (i < html.length) {
    if (html.startsWith("<!--", i)) { const e = html.indexOf("-->", i); i = e < 0 ? html.length : e + 3; continue; }
    if (html.startsWith("<!", i)) { i = html.indexOf(">", i) + 1; continue; }
    if (html.startsWith("</", i)) {
      const e = html.indexOf(">", i);
      const name = html.slice(i + 2, e).trim().toUpperCase();
      const at = stack.map((n) => n.tagName).lastIndexOf(name);
      if (at > 0) stack.length = at;
      i = e + 1;
      continue;
    }
    tagRe.lastIndex = i;
    const m = html[i] === "<" ? tagRe.exec(html) : null;
    if (m) {
      const el = doc.createElement(m[1]);
      for (const a of m[2].matchAll(/([^\s=/>"']+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+)))?/g)) {
        el.setAttribute(a[1], decode(a[2] ?? a[3] ?? a[4] ?? ""));
      }
      stack[stack.length - 1].append(el);
      i = tagRe.lastIndex;
      if (el.tagName === "SCRIPT" || el.tagName === "STYLE") { // raw text: skip it
        const e = html.toLowerCase().indexOf(`</${m[1].toLowerCase()}`, i);
        i = e < 0 ? html.length : html.indexOf(">", e) + 1;
      } else if (!m[3] && !VOID.has(m[1].toLowerCase())) {
        stack.push(el);
      }
      continue;
    }
    const next = html.indexOf("<", i + 1);
    const text = html.slice(i, next < 0 ? html.length : next);
    if (text) stack[stack.length - 1].append(decode(text));
    i = next < 0 ? html.length : next;
  }
  const nodes = [...top.childNodes];
  top.replaceChildren();
  return nodes;
}

// ------------------------------------------------------------ AG Grid ---
// Stands in for the AG Grid API calls app.js makes. Cell values, sorting and
// the quick filter follow AG Grid 36.1: a value comes from valueGetter or the
// field; sorting compares values with the column comparator or the default
// comparator (so numeric strings sort as text); the quick filter matches
// every word of the filter text against each row's getQuickFilterText or
// filter value (filterValueGetter, else the value), uppercased, in visible
// columns only (includeHiddenColumnsInQuickFilter defaults to false). Column
// state is each column's {colId, width, hide, pinned, sort, sortIndex, flex}
// in display order, as getColumnState returns it.
function createGridStub() {
  const grids = [];
  const colId = (c) => c.colId ?? c.field;
  const defaultCompare = (a, b) => {
    if (a == null) return b == null ? 0 : -1;
    if (b == null) return 1;
    return a < b ? -1 : a > b ? 1 : 0;
  };
  function createGrid(el, options) {
    const getId = (data) => options.getRowId({ data });
    const node = (data) => ({ id: getId(data), data, rowPinned: undefined });
    let nodes = (options.rowData || []).map(node);
    const cols = () => options.columnDefs;
    const col = (id) => {
      const c = cols().find((x) => colId(x) === id);
      if (!c) throw new Error(`harness: no column ${id}`);
      return c;
    };
    const params = (c, n) => ({ data: n.data, node: n, colDef: c, column: c, api });
    const valueOf = (c, n) => (c.valueGetter ? c.valueGetter(params(c, n)) : c.field ? n.data[c.field] : undefined);
    const quickText = (n) => cols().filter((c) => !c.hide || options.includeHiddenColumnsInQuickFilter).map((c) => {
      let v = c.filterValueGetter ? c.filterValueGetter(params(c, n)) : valueOf(c, n);
      if (c.getQuickFilterText) v = c.getQuickFilterText({ ...params(c, n), value: v });
      return v == null ? "" : String(v).toUpperCase();
    }).join("\n");
    const passes = (n) => {
      if (options.isExternalFilterPresent?.() && !options.doesExternalFilterPass(n)) return false;
      const words = String(options.quickFilterText || "").toUpperCase().split(" ").filter(Boolean);
      const text = words.length ? quickText(n) : "";
      return words.every((w) => text.includes(w));
    };
    const modelUpdated = () => options.onModelUpdated?.({ api });
    const STATE_KEYS = ["width", "hide", "pinned", "sort", "sortIndex", "flex"];
    const defaultColumnState = () => cols().map((c) => ({
      colId: colId(c), width: c.width ?? 200, hide: !!c.hide, pinned: c.pinned ?? null,
      sort: c.sort ?? null, sortIndex: c.sortIndex ?? (c.sort ? 0 : null), flex: c.flex ?? null,
    }));
    let columnState = null;
    const api = {
      el, options, log: [],
      setGridOption(k, v) {
        options[k] = v;
        if (k === "rowData") nodes = (v || []).map(node); // getRowId keeps identities, as AG Grid does
        if (k === "rowData" || k === "quickFilterText") modelUpdated();
      },
      getGridOption: (k) => options[k],
      onFilterChanged: modelUpdated,
      forEachNode: (cb) => nodes.forEach(cb),
      forEachNodeAfterFilter: (cb) => nodes.filter(passes).forEach(cb),
      getRowNode: (id) => nodes.find((n) => n.id === id),
      applyTransaction({ add = [], update = [], remove = [] }) {
        const gone = new Set(remove.map(getId));
        nodes = nodes.filter((n) => !gone.has(n.id));
        for (const d of update) { const n = api.getRowNode(getId(d)); if (n) n.data = d; }
        nodes = [...add.map(node), ...nodes];
        api.log.push(["applyTransaction", { add: add.length, update: update.map(getId), remove: remove.length }]);
        modelUpdated();
      },
      flashCells(p) { api.log.push(["flashCells", (p.rowNodes || []).map((n) => n.id)]); },
      refreshCells(p = {}) { api.log.push(["refreshCells", (p.rowNodes || []).map((n) => n.id), { force: !!p.force, columns: p.columns || null }]); },
      refreshClientSideRowModel(step) { api.log.push(["refreshClientSideRowModel", step]); modelUpdated(); },
      exportDataAsCsv(p = {}) { api.log.push(["exportDataAsCsv", p]); api.lastCsvParams = p; },
      getColumnState: () => JSON.parse(JSON.stringify(columnState ||= defaultColumnState())),
      applyColumnState({ state = [], applyOrder = false } = {}) {
        const current = api.getColumnState();
        const byId = new Map(current.map((c) => [c.colId, c]));
        let allFound = true;
        for (const item of state) {
          const c = byId.get(item.colId);
          if (!c) { allFound = false; continue; }
          for (const k of STATE_KEYS) if (k in item) c[k] = item[k];
        }
        if (applyOrder) {
          const named = state.map((i) => byId.get(i.colId)).filter(Boolean);
          columnState = [...named, ...current.filter((c) => !named.includes(c))];
        } else {
          columnState = current;
        }
        api.log.push(["applyColumnState", { state, applyOrder }]);
        return allFound;
      },
      resetColumnState() { columnState = defaultColumnState(); api.log.push(["resetColumnState"]); },
      // Test helpers (not AG Grid API).
      // What the grid does after a user acts: fire("sortChanged", { source: "uiColumnSorted" }).
      fire(type, extra = {}) {
        const handler = options[`on${type[0].toUpperCase()}${type.slice(1)}`];
        if (handler) handler({ type, api, ...extra });
      },
      columnDef: col,
      valueOf: (id, rowId) => valueOf(col(id), api.getRowNode(rowId)),
      cellText(id, rowId) {
        const c = col(id), n = api.getRowNode(rowId), value = valueOf(c, n);
        return c.valueFormatter ? c.valueFormatter({ ...params(c, n), value }) : value;
      },
      sortedIds(id, dir = "asc") {
        const c = col(id), cmp = c.comparator || defaultCompare;
        const sorted = nodes.filter(passes).sort((a, b) => cmp(valueOf(c, a), valueOf(c, b), a, b, false));
        return (dir === "desc" ? sorted.reverse() : sorted).map((n) => n.id);
      },
      shownIds: () => nodes.filter(passes).map((n) => n.id),
    };
    grids.push(api);
    return api;
  }
  return { grids, stub: { createGrid, themeQuartz: { withParams: (p) => ({ params: p }) } } };
}

// --------------------------------------------------------------- page ---
const REPLY = Symbol("reply");

function createPage(fixture) {
  const doc = new Document();
  const [htmlEl] = parseHTML(doc, fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"))
    .filter((n) => n.nodeType === 1 && n.tagName === "HTML");
  doc.documentElement = htmlEl;
  htmlEl.parentNode = doc;

  const calls = [];
  const routes = new Map(Object.entries(fixture));
  const unhandled = [];
  const grid = createGridStub();
  const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));

  async function fetchStub(url, opts = {}) {
    const method = (opts.method || "GET").toUpperCase();
    const [p, query = ""] = String(url).split("?");
    const call = { method, path: p, query, body: opts.body ? JSON.parse(opts.body) : undefined };
    calls.push(call);
    let handler = routes.get(`${method} ${p}?${query}`) ?? routes.get(`${method} ${p}`);
    if (handler === undefined) handler = h.reply({ detail: `harness: no stub for ${method} ${p}` }, 404);
    let r = typeof handler === "function" ? await handler(call) : handler;
    if (!(r && r[REPLY])) r = h.reply(r);
    const body = clone(r.body);
    return {
      ok: r.status >= 200 && r.status < 300,
      status: r.status,
      statusText: "",
      json: async () => { if (body === undefined) throw new SyntaxError("no body"); return body; },
    };
  }

  // localStorage: per-page, empty at start; tests seed it through h.storage
  // and make every call throw (a private window, blocked site data) with
  // h.storageThrows = true.
  const storage = new Map();
  const blocked = (what) => { const e = new Error(`The operation is insecure (${what}).`); e.name = "SecurityError"; return e; };
  const localStorageStub = {
    getItem(k) { if (h.storageThrows) throw blocked("getItem"); return storage.has(String(k)) ? storage.get(String(k)) : null; },
    setItem(k, v) { if (h.storageThrows) throw blocked("setItem"); storage.set(String(k), String(v)); },
    removeItem(k) { if (h.storageThrows) throw blocked("removeItem"); storage.delete(String(k)); },
  };

  let hash = "";
  const sandbox = {
    document: doc,
    location: {
      origin: "http://127.0.0.1:8787",
      get hash() { return hash; },
      set hash(v) {
        const next = v ? (String(v).startsWith("#") ? String(v) : `#${v}`) : "";
        if (next === hash) return; // like browsers: no hashchange for the same hash
        hash = next;
        queueMicrotask(() => sandbox.dispatchEvent(new Event("hashchange", { bubbles: false })));
      },
    },
    fetch: fetchStub,
    setTimeout: () => 0, // toasts stay up, so tests can read every one of them
    clearTimeout: () => {},
    confirm: () => h.confirmAnswer,
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
    performance,
    innerWidth: 1440,
    innerHeight: 900,
    agGrid: grid.stub,
    localStorage: localStorageStub,
    console,
    queueMicrotask,
  };
  const win = new EventTargetish();
  sandbox.addEventListener = win.addEventListener.bind(win);
  sandbox.removeEventListener = win.removeEventListener.bind(win);
  sandbox.dispatchEvent = (evt) => { evt.target = sandbox; for (const fn of [...(win._listeners[evt.type] || [])]) fn(evt); return true; };
  sandbox.window = sandbox;

  const h = {
    calls,
    storage,
    storageThrows: false,
    confirmAnswer: true,
    reply: (body, status = 200) => ({ [REPLY]: true, status, body }),
    netError: () => { throw new TypeError("Failed to fetch"); },
    route(method, p, handler) { routes.set(`${method} ${p}`, handler); },
    fixture: (key) => clone(fixture[key]),
    defer() {
      let resolve, reject;
      const promise = new Promise((a, b) => { resolve = a; reject = b; });
      return { promise, resolve, reject };
    },
    async settle(turns = 25) { for (let t = 0; t < turns; t++) await new Promise((r) => setImmediate(r)); },
    async boot() { doc.dispatchEvent(new Event("DOMContentLoaded")); await h.settle(); },
    $: (sel, root = doc) => root.querySelector(sel),
    $$: (sel, root = doc) => root.querySelectorAll(sel),
    async click(el) { if (!el) throw new Error("harness: click on nothing"); el.click(); await h.settle(); },
    async key(el, key, init = {}) {
      const evt = new Event("keydown", { key, ...init });
      el.dispatchEvent(evt);
      await h.settle();
      return { defaultPrevented: evt.defaultPrevented };
    },
    async input(el, value) { el.value = value; el.dispatchEvent(new Event("input")); await h.settle(); },
    fire(el, type, init = {}) { el.dispatchEvent(new Event(type, init)); }, // mouseover, focusin...
    toasts: () => doc.querySelectorAll("#toasts .toast").map((t) => ({ text: t.textContent, err: t.classList.contains("err") })),
    grid: () => grid.grids[grid.grids.length - 1],
    gridCount: () => grid.grids.length,
    count: (method, p) => calls.filter((c) => c.method === method && c.path === p).length,
    get unhandled() { return unhandled; },
  };
  sandbox.h = h;

  const context = vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(ROOT, "web", "app.js"), "utf8"), context, { filename: "web/app.js" });
  return { context, h, unhandled };
}

async function main() {
  const input = JSON.parse(fs.readFileSync(0, "utf8"));
  const page = createPage(input.fixture || {});
  process.on("unhandledRejection", (reason) => page.unhandled.push(String(reason?.message ?? reason)));
  let result = null;
  let error = null;
  try {
    const run = vm.runInContext(`(async (h) => {\n${input.script}\n})`, page.context, { filename: "test-script.js" });
    result = await run(page.h);
    await page.h.settle();
  } catch (e) {
    error = (e && e.stack) || String(e);
  }
  process.stdout.write(JSON.stringify({ result: result ?? null, error, unhandled: page.unhandled, toasts: page.h.toasts() }) + "\n");
}

main();
