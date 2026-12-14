"""FastAPI application: the integration layer.

Wiring rules:
- The gateway (real sandbox or mock) is the source of truth for invoices;
  the store holds a normalized cache plus everything PayPal doesn't know
  about (reminder history, events, settings, the demo clock offset).
- AI failures NEVER surface as HTTP errors: ai.skills falls back
  deterministically and tags results with `source` so the UI can say which
  brain produced them.
- Reminder rows are only read-then-written under ``AppState.chase_lock``, and
  a draft is only ever sent while the dunning policy still wants it for the
  invoice as it is *now* (stage, day count, amount due). A stale or
  duplicate draft is retired, never sent.
- Gateway, HTTP and validation errors share one JSON envelope:
  {error, message, status_code, debug_id}.
- Requests must name an allowed Host, and browser writes must come from the
  app's own origin (DNS rebinding, CSRF): see RequestGuard.
- PayPal webhooks (POST /webhooks/paypal) and the simulator's loopback take
  one path, paypal.webhooks.WebhookReceiver: verified, deduped on the event
  id, then the invoice is re-fetched through the gateway. The UI polls
  /api/status for the webhook sequence number to refresh within seconds.
- Every agent action is one row in the activity log (GET /api/activity),
  stamped with the virtual clock and attributed to an actor: the user, the
  autopilot, a webhook, the simulator, or an MCP client.
- The policy shows its work: each chase card carries dunning's Decision
  (stage and why, caps, stop condition, final-notice lock), and the queue
  lists the due invoices a pacing rule holds back today.
- GET /api/scoreboard (the Scoreboard page) only reads: one row per client
  with the dashboard's own money rules and each client's next action from
  the dunning policy (core/scoreboard.py). It drafts and sends nothing.
- POST /mcp serves the same operations to MCP clients such as Claude Code
  (billhound.mcp_server). The routes and the MCP tools share AppState's
  service methods, each naming the actor the activity log credits, so an
  agent works the live book under the same lock and the same policy.
- Demo-only endpoints hard-fail outside PayPal simulator mode.
- GET /api/status says truthfully which brain drafts (Claude connected, AI
  unavailable with the HTTP status, or deterministic templates) and which
  PayPal (the simulator or the sandbox); it never calls a model itself.
- BILLHOUND_SHARED_DEMO=1 (simulator only) adds the shared-demo guards: an
  idle auto-reset and global rate limits (billhound.shared_demo).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from . import __version__
from .ai.provider import ai_status, pick_provider
from .ai.screen import pick_screen
from .ai import skills
from .ai import injection
from .config import SANDBOX_HOST_SUFFIX, Settings, MODE_DEMO
from .core import dunning, scoreboard
from .core.clock import Clock
from .core.models import (
    AITelemetry,
    Brief,
    ClientStats,
    ExtractResult,
    Invoice,
    InvoiceDraftInput,
    ReminderDraft,
    STATUS_DRAFT,
    TONES,
    money_text,
)
from .core.store import ACTORS, Store
from .paypal.base import PayPalError, PayPalGateway
from .paypal.mock import MockPayPal
from .paypal.seed import seed_demo_data
from .paypal.webhooks import MAX_BODY_BYTES, WEBHOOK_PATH, WebhookReceiver
from .mcp_server import MCP_PATH, MCPEndpoint
from .shared_demo import SharedDemo, SharedDemoGuard

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


# ---------------------------------------------------------- error envelope --
_ERROR_NAMES = {
    400: "BAD_REQUEST",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMITED",
}
_LOC_ROOTS = ("body", "query", "path", "header", "cookie")


def _error_body(status: int, name: str, message: str, *, debug_id: str = "", **extra) -> dict:
    """The one error shape every endpoint returns: PayPalError.to_dict()'s keys,
    with ``status_code`` always the HTTP status. app.js shows ``message``."""
    return {"error": name, "message": message, "status_code": status, "debug_id": debug_id, **extra}


def _error_response(status: int, name: str, message: str, *, headers=None, **extra) -> JSONResponse:
    return JSONResponse(
        status_code=status, content=_error_body(status, name, message, **extra), headers=headers
    )


def _paypal_error_body(exc: PayPalError) -> dict:
    status = exc.status_code if 400 <= exc.status_code < 600 else 502
    return _error_body(status, exc.name, exc.message, debug_id=exc.debug_id)


def _field_path(loc) -> str:
    """("body", "draft", "items", 0, "unit_amount") -> "draft.items[0].unit_amount"."""
    parts = list(loc)
    root = parts.pop(0) if parts and parts[0] in _LOC_ROOTS else ""
    path = ""
    for part in parts:
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else str(part))
    return path or ("request body" if root == "body" else root or "request")


def _validation_message(errors: list[dict]) -> str:
    """A sentence for the UI toast, never the raw pydantic list."""
    parts = []
    for err in errors[:3]:
        if err["type"] == "json_invalid":
            parts.append("the request body is not valid JSON")
            continue
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{_field_path(err['loc'])}: {msg}")
    if len(errors) > 3:
        parts.append(f"and {len(errors) - 3} more")
    return "; ".join(parts) or "invalid request"


# ------------------------------------------------------------ host / origin --
#: Always served: loopback names, plus Starlette's TestClient default host.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})
_WILDCARD_BINDS = frozenset({"", "0.0.0.0", "::"})
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
#: Health checks (Render's, the Docker HEALTHCHECK) may send any Host; the
#: status payload holds nothing private.
_ANY_HOST_PATHS = frozenset({"/api/status"})
#: PayPal posts webhooks to whatever public name the listener was registered
#: under (a tunnel, a custom domain); the receiver's signature check is the
#: gate there. Every other path keeps the allow-list, so a tunnel to a
#: sandbox-mode Billhound serves only this (and the health check).
_ANY_HOST_WRITES = frozenset({WEBHOOK_PATH})


def _split_host(value: str) -> tuple[str, Optional[int]]:
    """Parse a Host header: "Example.com:8787" -> ("example.com", 8787),
    "[::1]" -> ("::1", None). A malformed port parses as -1 (matches nothing)."""
    value = value.strip().lower()
    port: Optional[str] = None
    if value.startswith("["):  # IPv6 literal
        host, _, rest = value[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else None
    elif value.count(":") == 1:
        host, _, port = value.partition(":")
    else:
        host = value
    try:
        number = int(port) if port else None
    except ValueError:
        number = -1
    return host.rstrip("."), number


def _origin_hostport(origin: str) -> Optional[tuple[str, int]]:
    """Parse an Origin: https://Example.com -> ("example.com", 443).
    None for "null" (sandboxed frames, file:// pages) or junk."""
    try:
        parts = urlsplit(origin.strip())
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    return parts.hostname.rstrip("."), port or (443 if parts.scheme == "https" else 80)


def configured_hosts(environ: Optional[Mapping[str, str]] = None) -> frozenset[str]:
    """Public hostnames this deployment answers to.

    BILLHOUND_ALLOWED_HOSTS is a comma-separated list ("*" allows any Host);
    Render's RENDER_EXTERNAL_HOSTNAME is always included when it is set, so
    the hosted demo works with no configuration.
    """
    env = os.environ if environ is None else environ
    raw = f"{env.get('BILLHOUND_ALLOWED_HOSTS', '')},{env.get('RENDER_EXTERNAL_HOSTNAME', '')}"
    hosts: set[str] = set()
    for entry in (e.strip() for e in raw.split(",")):
        if entry == "*":
            hosts.add("*")
        elif "://" in entry:
            parsed = _origin_hostport(entry)
            if parsed:
                hosts.add(parsed[0])
        elif entry:
            hosts.add(_split_host(entry)[0])
    return frozenset(hosts)


def allowed_hosts(settings: Settings, public: frozenset[str]) -> Optional[frozenset[str]]:
    """Every Host name served: loopback, a specific BILLHOUND_HOST bind
    address, and the public names. None means any host ("*")."""
    if "*" in public:
        return None
    hosts = set(LOCAL_HOSTS) | public
    bind = _split_host(settings.host)[0]
    if bind not in _WILDCARD_BINDS:
        hosts.add(bind)
    return frozenset(hosts)


class RequestGuard:
    """Refuse requests a browser was tricked into making (pure ASGI middleware).

    - DNS rebinding: a hostile page whose domain is re-pointed at this server
      still sends its own name in Host, so every request must name an allowed
      host (the health check and PayPal's webhook deliveries excepted).
    - CSRF: a write (POST/PUT/PATCH/DELETE) carrying an Origin must come from
      this origin or a configured public host; "null" and foreign origins are
      refused. A write with no Origin (curl, scripts, tests) passes unless
      Sec-Fetch-Site says another site sent it; current browsers attach
      Origin to every write, so the UI's own requests always carry one.
    """

    def __init__(self, app: ASGIApp, *, hosts: Optional[frozenset[str]], trusted: frozenset[str]) -> None:
        self.app = app
        self.hosts = hosts
        self.trusted = trusted

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            refusal = self._refusal(scope)
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _refusal(self, scope: Scope) -> Optional[JSONResponse]:
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        method = scope["method"]
        any_host = (method in ("GET", "HEAD") and scope["path"] in _ANY_HOST_PATHS) or (
            method == "POST" and scope["path"] in _ANY_HOST_WRITES
        )
        if self.hosts is not None and not any_host and _split_host(host)[0] not in self.hosts:
            return _error_response(
                400,
                "INVALID_HOST",
                f"this server does not answer to Host {host[:100]!r}; "
                "add the name to BILLHOUND_ALLOWED_HOSTS to serve it",
            )
        if method not in _UNSAFE_METHODS:
            return None
        origin = headers.get("origin")
        if origin is None:
            cross = headers.get("sec-fetch-site", "") in ("cross-site", "same-site")
        else:
            cross = not self._same_origin(origin, host)
        if cross:
            return _error_response(
                403,
                "CROSS_SITE_REQUEST",
                "refused a request from another site: changes can only be made "
                "from Billhound's own page",
            )
        return None

    def _same_origin(self, origin: str, host: str) -> bool:
        parsed = _origin_hostport(origin)
        if parsed is None:
            return False
        origin_host, origin_port = parsed
        if origin_host in self.trusted:
            return True
        req_host, req_port = _split_host(host)
        # Behind a TLS proxy the Host carries no port; compare names only then.
        return origin_host == req_host and (req_port is None or req_port == origin_port)


class SimulatorWebhooks:
    """Deliver the simulator's queued webhook events once a request is answered.

    PayPal notifies an app after the API call that changed an invoice has
    returned; the built-in simulator does the same, through the receiver
    that POST /webhooks/paypal uses (pure ASGI middleware; a no-op unless
    the gateway is the simulator and it queued something).
    """

    def __init__(self, app: ASGIApp, *, state: "AppState") -> None:
        self.app = app
        self.state = state

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.app(scope, receive, send)
        finally:
            gateway = self.state.gateway
            if scope["type"] == "http" and isinstance(gateway, MockPayPal) and gateway.pending_webhooks:
                await run_in_threadpool(gateway.deliver_webhooks)


async def _bounded_body(request: Request, limit: int = MAX_BODY_BYTES) -> Optional[bytes]:
    """The raw request body, or None once it exceeds ``limit`` (read no further)."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        return None
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


class RevalidatingStaticFiles(StaticFiles):
    """Asset URLs carry no version (/assets/app.js), so browsers must revalidate
    on every load (a cheap ETag 304) instead of guessing a freshness window and
    running the previous release's code after an upgrade."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# ------------------------------------------------------------ chase helpers --
def _ai_fields(telemetry: Optional[AITelemetry]) -> Optional[dict]:
    """An AI run as an activity row keeps it: the measurements and the chip's
    label (its tooltip lines are left to the draft itself)."""
    return telemetry.model_dump(mode="json", exclude={"details"}) if telemetry else None


def _book_key(settings: Settings) -> str:
    """Which invoice book this process serves: the simulator, or one sandbox
    app. Demo and sandbox can share a DB file; this keeps their state apart."""
    if settings.is_demo:
        return MODE_DEMO
    account = f"{settings.paypal_api_base}|{settings.paypal_client_id}"
    return "sandbox:" + hashlib.sha256(account.encode()).hexdigest()[:16]


def _quotes_amount(draft: ReminderDraft, amount: str) -> bool:
    """Every draft quotes the balance it was written for (skills._lint_reminder
    guarantees it), so a draft that does not quote today's balance is stale."""
    text = f"{draft.subject}\n{draft.note}".replace(",", "")
    return re.search(rf"(?<![\d.]){re.escape(amount)}(?!\d)", text) is not None


def _stale_reason(draft: ReminderDraft, invoice: Invoice, stage: str, today: date) -> Optional[str]:
    """Why a pending draft no longer fits its invoice (None: still current).

    A draft is written against one moment: the invoice's stage, its day count
    and its balance. When any of them moves the copy is wrong ("48 days past
    due" on day 55, the pre-payment balance after a partial payment). Day
    counts move daily, so a draft is good for the app day it was written on:
    at most one redraft per invoice per day, and none on a same-day reload.
    """
    if draft.stage != stage:
        return f"the invoice is now at the {stage} stage"
    if draft.created_at is None or draft.created_at.date() != today:
        return f"the invoice is now {invoice.days_overdue(today)} days overdue"
    if not _quotes_amount(draft, invoice.due_amount):
        return f"the amount due is now {money_text(invoice.due_amount, invoice.currency)}"
    return None


def _sandbox_page(url: Optional[str]) -> Optional[str]:
    """A paypal.com page link the UI may open: https on a sandbox host only
    (this app never touches LIVE PayPal), never javascript: or the like."""
    if not url:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme != "https" or not (
        host == SANDBOX_HOST_SUFFIX.lstrip(".") or host.endswith(SANDBOX_HOST_SUFFIX)
    ):
        return None
    return url


def invoice_links(invoice: Invoice, *, simulated: bool) -> dict:
    """Where an invoice can be seen on PayPal: the invoicer's view ("Open in
    PayPal") and the payer's view ("Client view"). The simulator's invoices
    exist nowhere on paypal.com, so in PayPal simulator mode both are None."""
    if simulated:
        return {"simulated": True, "paypal": None, "client": None}
    return {
        "simulated": False,
        "paypal": _sandbox_page(invoice.merchant_link),
        "client": _sandbox_page(invoice.pay_link),
    }


@dataclass(frozen=True)
class ReminderSend:
    """What AppState.send_reminder did, or on a dry run would do: the draft,
    the invoice as PayPal has it now, and today's dunning decision."""

    reminder: ReminderDraft
    invoice: Invoice
    decision: dunning.Decision
    sent: bool
    edited: bool = False


# ------------------------------------------------------------ request DTOs --
class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class CreateInvoiceRequest(BaseModel):
    draft: InvoiceDraftInput
    send: bool = True


class RemindRequest(BaseModel):
    subject: str = Field(min_length=1, max_length=200)
    note: str = Field(min_length=1, max_length=2000)


class RecordPaymentRequest(BaseModel):
    amount: Optional[str] = None  # None -> full remaining balance
    method: str = "OTHER"


class ApproveRequest(BaseModel):
    """Optional human edits applied to the draft right before sending."""

    subject: Optional[str] = Field(default=None, max_length=200)
    note: Optional[str] = Field(default=None, max_length=2000)


class SettingsRequest(BaseModel):
    tone: Optional[str] = None
    autopilot: Optional[bool] = None


class CommandRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class SimulateRequest(BaseModel):
    invoice_id: str
    # pay | partial: the client pays; refund: the merchant refunds in PayPal.
    action: Literal["pay", "partial", "refund"] = "pay"
    fraction: float = 1.0


class AdvanceRequest(BaseModel):
    days: int = Field(ge=1, le=120)


# ---------------------------------------------------------------- app state --
class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self.book = _book_key(settings)
        self._forget_other_book()
        offset = int(self.store.get_kv("clock_offset_days", "0") or 0)
        self.clock = Clock(offset if settings.is_demo else 0)
        # The activity log is stamped with this same virtual clock.
        self.store.clock = self.clock
        self.provider = pick_provider(settings)
        # With an Anthropic key: Claude Haiku 5.5's warn-only injection screen.
        self.screen = pick_screen(settings)
        # Held by everything that reads reminder rows and then writes them
        # (drafting, approve, dismiss, redraft, autopilot, payments), so two
        # tabs or a double click can never draft twice or send one reminder
        # twice. One process serves the app (uvicorn, one worker).
        self.chase_lock = threading.RLock()
        self.gateway: PayPalGateway = self._build_gateway()
        # One receiver for PayPal's deliveries and the simulator's loopback.
        self.webhooks = WebhookReceiver(self)
        if isinstance(self.gateway, MockPayPal):
            self.gateway.webhook_listener = self.webhooks.receive
        # A hosted instance many visitors share (config refuses it outside demo mode).
        self.shared: Optional[SharedDemo] = (
            SharedDemo(
                lambda: self.reset_demo_book(actor="simulator", reason="idle"),
                fresh=self.seeded_at_start,
            )
            if settings.shared_demo and settings.is_demo
            else None
        )

    def _forget_other_book(self) -> None:
        """Demo and sandbox may share one DB file. When this process serves a
        different book than the last run did, drop what was derived from the
        other one (cached brief, activity feed), so simulator data never shows
        in sandbox mode or vice versa. Reminder rows are keyed by invoice id
        and stay with their own book."""
        if self.store.get_kv("book") == self.book:
            return
        self.store.set_kv("brief_cache", "")
        self.store.set_kv("brief_fingerprint", "")
        self.store.clear_events()
        self.store.clear_webhooks()
        self.store.set_kv("book", self.book)

    def _build_gateway(self) -> PayPalGateway:
        self.seeded_at_start = False
        if self.settings.is_demo:
            gw = MockPayPal(self.settings.db_path, self.clock)
            if self.store.get_kv("demo_seeded") != "1":
                self.seeded_at_start = True
                n = seed_demo_data(gw, self.clock)
                self.store.set_kv("demo_seeded", "1")
                self.store.log_event("demo.seeded", {"count": n}, actor="simulator")
            return gw
        from .paypal.client import SandboxPayPal

        return SandboxPayPal(
            client_id=self.settings.paypal_client_id,
            client_secret=self.settings.paypal_client_secret,
            api_base=self.settings.paypal_api_base,
            webhook_id=self.settings.paypal_webhook_id,
        )

    # -------------------------------------------------------------- helpers --
    @property
    def tone(self) -> str:
        t = self.store.get_kv("tone", "neutral")
        return t if t in TONES else "neutral"

    @property
    def autopilot(self) -> bool:
        return self.store.get_kv("autopilot", "0") == "1"

    def refresh_invoices(self) -> list:
        invoices = self.gateway.list_invoices()
        # A list entry can be sparser than a GET of the same invoice (PayPal's
        # list often omits the view URLs): keep links an earlier read gave.
        cached = {inv.id: inv for inv in self.store.all_invoices()}
        for inv in invoices:
            known = cached.get(inv.id)
            if known is not None:
                inv.pay_link = inv.pay_link or known.pay_link
                inv.merchant_link = inv.merchant_link or known.merchant_link
        self.store.replace_all_invoices(invoices)
        return invoices

    def links(self, invoice: Invoice) -> dict:
        return invoice_links(invoice, simulated=self.settings.is_demo)

    def invoice_view(self, invoice: Invoice, today: date) -> dict:
        """An invoice as the UI shows it: the model, its age, its links."""
        return {
            **invoice.model_dump(mode="json"),
            "days_overdue": invoice.days_overdue(today),
            "links": self.links(invoice),
        }

    def ai_name(self) -> str:
        return self.provider.name if self.provider else "deterministic"

    @property
    def book_generation(self) -> int:
        """How many times the simulator book was reset: an open tab that sees
        it move (another tab, another visitor, the idle reset) reloads."""
        try:
            return int(self.store.get_kv("book_generation", "0") or 0)
        except ValueError:
            return 0

    def reset_demo_book(self, *, actor: str, reason: str) -> int:
        """Put the PayPal simulator's book back to its seeded state: invoices,
        the clock, reminder history, the cached brief, the activity and webhook
        logs. On a shared demo the settings a visitor can change (tone,
        autopilot) go back to their defaults too, so the next visitor starts
        where everyone does. Returns how many invoices were seeded."""
        gw = self.gateway
        assert isinstance(gw, MockPayPal)
        with self.chase_lock:
            gw.reset()
            self.clock.reset()
            self.store.set_kv("clock_offset_days", "0")
            self.store.set_kv("brief_cache", "")  # a cached brief would contradict the fresh book
            self.store.set_kv("brief_fingerprint", "")
            self.store.replace_all_invoices([])
            self.store.set_kv("demo_seeded", "0")
            n = seed_demo_data(gw, self.clock)
            self.store.set_kv("demo_seeded", "1")
            with self.store._conn() as conn:  # clear reminder history
                conn.execute("DELETE FROM reminders")
            self.store.clear_events()
            self.store.clear_webhooks()
            if self.shared is not None:
                self.store.set_kv("tone", "neutral")
                self.store.set_kv("autopilot", "0")
            self.store.set_kv("book_generation", str(self.book_generation + 1))
            facts: dict = {"count": n, "reason": reason}
            if reason == "idle" and self.shared is not None:
                facts["idle_minutes"] = self.shared.idle_seconds // 60
            self.store.log_event("demo.reset", facts, actor=actor)
            self.refresh_invoices()
        if self.shared is not None:
            self.shared.book_was_reset()
        return n


    # -------------------------------------------------------- service layer --
    # The operations behind both the HTTP routes and the MCP tools
    # (billhound.mcp_server). Each takes the actor the activity log credits:
    # "user" for the app's own pages, "mcp" for an MCP client.
    def log_extract(self, result: ExtractResult, *, via: str, actor: str) -> None:
        self.store.log_event(
            "extract",
            {
                "source": result.source,
                "confidence": result.confidence,
                "client": result.client_name or "",
                "via": via,
                # Sentences dropped as instruction-like before any brain read them.
                "ignored_instructions": len(result.ignored_instructions),
                "ai": _ai_fields(result.telemetry),
                # The second-model screen's verdict and what it cost, when one ran.
                "screen": (
                    {
                        "status": result.screen.status,
                        "model": result.screen.model,
                        "cost_usd": result.screen.telemetry.cost_usd if result.screen.telemetry else None,
                    }
                    if result.screen
                    else None
                ),
            },
            actor=actor,
        )

    def extract_invoice(self, text: str, *, via: str, actor: str) -> ExtractResult:
        """An invoice draft read from free text, for review: nothing is created."""
        result = skills.extract_invoice(self.provider, text, today=self.clock.today(), screen=self.screen)
        self.log_extract(result, via=via, actor=actor)
        return result

    def create_invoice(
        self, draft: InvoiceDraftInput, *, send: bool, actor: str
    ) -> tuple[Invoice, Optional[PayPalError]]:
        """Create the invoice in PayPal and, with ``send``, send it.

        Returns the invoice, and the send's error when sending failed after
        the invoice was created. The invoice exists in PayPal either way
        (cached and logged), so the caller must say so: a blind retry of
        "create & send" would bill the same work twice.
        """
        inv = self.gateway.create_draft(draft)
        send_error: Optional[PayPalError] = None
        if send:
            try:
                inv = self.gateway.send(inv.id)
            except PayPalError as exc:
                send_error = exc
                try:  # a send can fail after taking effect (e.g. its read-back GET)
                    inv = self.gateway.get(inv.id)
                except PayPalError:
                    pass
                if inv.status != STATUS_DRAFT:
                    send_error = None  # it went out after all
        self.store.upsert_invoices([inv])
        self.store.log_event(
            "invoice.created",
            {"id": inv.id, "number": inv.number, "total": inv.total, "sent": inv.status != STATUS_DRAFT},
            actor=actor,
        )
        if send_error is not None:
            self.store.log_event(
                "invoice.send_failed",
                {"id": inv.id, "number": inv.number, "error": send_error.message},
                actor=actor,
            )
        return inv, send_error

    def chase_plan(self, today: date, invoices: Optional[list] = None) -> tuple[list, dict, list]:
        """The invoices needing a nudge now, the reminder history, and the due
        invoices a pacing rule holds back (see dunning.plan_book).

        ``invoices`` defaults to a fresh gateway listing of the whole book.

        A reminder the user explicitly dismissed ("Skip") snoozes its invoice
        for one cooldown window (dunning's snooze rule); a superseded draft
        (redraft, stale, left the plan) has no such effect.
        """
        if invoices is None:
            invoices = self.refresh_invoices()
        sent_stats = self.store.sent_reminder_stats()
        plan, held = dunning.plan_book(invoices, sent_stats, today, self.store.dismissed_stamps())
        return plan, sent_stats, held

    def reconcile_pending(
        self,
        plan: list,
        today: date,
        *,
        actor: str,
        only: Optional[str] = None,
        retire: bool = True,
    ) -> tuple[dict, int]:
        """Retire every pending draft that must not go out; return the rest.

        Keeps at most one pending draft per invoice (the newest), and only if
        the invoice is in today's plan and the draft still fits it
        (_stale_reason). Everything else becomes "superseded": housekeeping,
        never a user snooze; a stale draft is logged with why. Returns
        ({invoice_id: draft}, the number of planned invoices whose draft was
        stale). ``only`` limits the pass to one invoice's drafts; with
        ``retire=False`` it changes nothing and only reports what is current.
        Call with chase_lock held.
        """
        planned = {p["invoice"].id: p for p in plan}
        current: dict[str, ReminderDraft] = {}
        stale: set[str] = set()
        for rem in reversed(self.store.reminders_by_status("pending")):  # newest first
            if only is not None and rem.invoice_id != only:
                continue
            p = planned.get(rem.invoice_id)
            if p is not None and rem.invoice_id not in current:
                why = _stale_reason(rem, p["invoice"], p["stage"], today)
                if why is None:
                    current[rem.invoice_id] = rem
                    continue
                stale.add(rem.invoice_id)
                if retire:
                    self.store.log_event(
                        "reminder.retired",
                        {"invoice_id": rem.invoice_id, "number": rem.invoice_number,
                         "stage": rem.stage, "reminder_id": rem.id, "reason": why},
                        actor=actor,
                    )
            if retire:
                self.store.mark_reminder(rem.id, "superseded")
        return current, len(stale - current.keys())

    def decision_for(self, inv: Invoice, sent_stats: dict, today: date) -> dunning.Decision:
        stats = sent_stats.get(inv.id) or {}
        return dunning.decide(
            invoice=inv,
            days_overdue=inv.days_overdue(today),
            sent_count=int(stats.get("count", 0)),
            last_sent_at=stats.get("last_sent_at"),
            today=today,
            skipped_at=self.store.dismissed_stamps().get(inv.id),
        )

    def pending_reminder(self, reminder_id: int) -> ReminderDraft:
        rem = self.store.get_reminder(reminder_id)
        if rem is None:
            raise HTTPException(404, "reminder not found")
        if rem.status != "pending":
            raise HTTPException(409, f"reminder is already {rem.status}")
        return rem

    def chase_item(self, p: dict, today: date, draft: Optional[ReminderDraft] = None) -> dict:
        """One invoice of the chase page: the invoice, why the policy has it
        where it is (the Decision), and instruction-like text its client
        name carried (the reminder greeted nobody with it)."""
        inv = p["invoice"]
        item = {
            "invoice": self.invoice_view(inv, today),
            "stage": p["stage"],
            "reason": p["reason"],
            "decision": p["decision"].to_dict(),
            "ignored_instructions": injection.detect(inv.client_name),
        }
        if draft is not None:
            item["reminder"] = draft.model_dump(mode="json")
        return item

    def write_draft(
        self,
        p: dict,
        today: date,
        *,
        sent_stats: dict,
        history: Optional[ClientStats],
        actor: str,
        tone: Optional[str] = None,
    ) -> ReminderDraft:
        """Write, store and log the pending reminder for one planned invoice
        (Claude when configured, else the template; ai.skills lints both).
        ``tone`` defaults to the tone setting. Call with chase_lock held."""
        inv = p["invoice"]
        draft = skills.draft_reminder(
            self.provider,
            invoice=inv,
            stage=p["stage"],
            tone=tone or self.tone,
            client_stats=history,
            prior_reminders=sent_stats.get(inv.id, {}).get("count", 0),
            today=today,
        )
        draft.created_at = self.clock.now()
        draft = self.store.add_reminder(draft)
        self.store.log_event(
            "reminder.drafted",
            {
                "invoice_id": inv.id, "number": inv.number, "stage": draft.stage,
                "tone": draft.tone, "source": draft.source, "reminder_id": draft.id,
                "days_overdue": inv.days_overdue(today),
                "ignored_instructions": len(injection.detect(inv.client_name)),
                "ai": _ai_fields(draft.telemetry),
            },
            actor=actor,
        )
        return draft

    def send_reminder(
        self,
        reminder_id: int,
        *,
        actor: str,
        via: str,
        subject: Optional[str] = None,
        note: Optional[str] = None,
        allow_final: bool = True,
        dry_run: bool = False,
        retry_hint: str = "reload the chase queue",
    ) -> ReminderSend:
        """Send one pending reminder through the gateway, if the policy still
        wants it for the invoice as PayPal has it right now.

        Check-then-send under the lock: concurrent approves of one draft send
        it once (the others get 409), and the policy is re-checked against the
        invoice as it is now, not as it was when the draft was written. A
        draft that no longer fits is retired with a 409. ``subject``/``note``
        are a person's edits. ``allow_final=False`` (an MCP client) raises
        dunning.FinalNoticeLocked for a final notice, judged on today's stage
        and the draft's. ``dry_run`` runs every check and changes nothing.
        """
        with self.chase_lock:
            rem = self.pending_reminder(reminder_id)
            today = self.clock.today()
            inv = self.gateway.get(rem.invoice_id)
            self.store.upsert_invoices([inv])
            plan, sent_stats, _ = self.chase_plan(today, [inv])
            if plan:
                if not allow_final and "final" in (plan[0]["stage"], rem.stage):
                    raise dunning.FinalNoticeLocked(inv, plan[0]["decision"])
                problem = _stale_reason(rem, inv, plan[0]["stage"], today)
            else:
                problem = self.decision_for(inv, sent_stats, today).reason
            if problem:
                if not dry_run:
                    # Never send copy written for another moment; the next queue
                    # load writes a fresh draft if a reminder is still due.
                    self.store.mark_reminder(reminder_id, "superseded")
                    self.store.log_event(
                        "reminder.retired",
                        {"invoice_id": rem.invoice_id, "number": rem.invoice_number, "stage": rem.stage,
                         "reminder_id": reminder_id, "reason": problem},
                        actor=actor,
                    )
                raise HTTPException(409, f"this reminder is out of date ({problem}); {retry_hint}")
            decision = plan[0]["decision"]
            if dry_run:
                return ReminderSend(rem, inv, decision, sent=False)
            edited = False
            if subject or note:
                subject = (subject or rem.subject).strip() or rem.subject
                note = (note or rem.note).strip() or rem.note
                if (subject, note) != (rem.subject, rem.note):
                    self.store.update_reminder_content(reminder_id, subject, note)
                    rem.subject, rem.note = subject, note
                    edited = True
            try:
                self.gateway.remind(rem.invoice_id, rem.subject, rem.note)
            except PayPalError as exc:
                # The draft stays pending, so the user can retry it.
                self.store.log_event(
                    "reminder.error",
                    {"invoice_id": rem.invoice_id, "number": rem.invoice_number, "stage": rem.stage,
                     "error": exc.message, "via": via},
                    actor=actor,
                )
                raise
            self.store.mark_reminder(reminder_id, "sent", sent=True, at=self.clock.now())
        self.store.log_event(
            "reminder.sent",
            {"invoice_id": rem.invoice_id, "number": rem.invoice_number, "stage": rem.stage,
             "via": via, "source": rem.source, "reminder_id": reminder_id, "edited": edited},
            actor=actor,
        )
        return ReminderSend(rem, inv, decision, sent=True, edited=edited)

    def brief_fingerprint(self, stats_now: dict, clients_now: list) -> str:
        """What a brief is about: the book, the brain, and every number it was
        given (stats carry the date). Equal fingerprint, same brief."""
        blob = json.dumps(
            {
                "book": self.book,
                "ai": self.ai_name(),
                "stats": stats_now,
                "clients": [c.model_dump(mode="json") for c in clients_now],
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def brief(self, *, force: bool, actor: str) -> tuple[Brief, bool]:
        """The cash-flow brief, and whether it was written just now.

        Cached per day AND per book state: a same-day payment, a new invoice,
        a sent reminder (risk grades) or a demo/sandbox switch all change the
        fingerprint, so the brief never contradicts the dashboard. ``force``
        writes a fresh one regardless.
        """
        today = self.clock.today()
        self.refresh_invoices()
        stats_now = self.store.stats(today)
        clients_now = self.store.client_stats(today)
        fingerprint = self.brief_fingerprint(stats_now, clients_now)
        if not force and self.store.get_kv("brief_fingerprint") == fingerprint:
            cached = self.store.cached_brief(today)
            if cached:
                return cached, False
        b = skills.weekly_brief(self.provider, stats=stats_now, clients=clients_now)
        b.generated_at = datetime.now(timezone.utc)
        self.store.cache_brief(b, today)
        self.store.set_kv("brief_fingerprint", fingerprint)
        self.store.log_event(
            "brief.generated",
            {"source": b.source, "forced": force, "ai": _ai_fields(b.telemetry)},
            actor=actor,
        )
        return b, True

    def advance_clock(self, days: int, *, actor: str) -> dict:
        """Move the PayPal simulator's clock forward (sandbox time is real)."""
        if not self.settings.is_demo:
            raise HTTPException(403, "time travel exists only in PayPal simulator mode")
        offset = self.clock.advance(days)
        self.store.set_kv("clock_offset_days", str(offset))
        self.store.log_event(
            "demo.time_travel",
            {"days": days, "offset": offset, "today": self.clock.today().isoformat()},
            actor=actor,
        )
        return {"today": self.clock.today().isoformat(), "offset_days": offset}


def create_app(settings: Settings) -> FastAPI:
    state = AppState(settings)
    # MCP clients (Claude Code and the like) drive the same book at POST /mcp,
    # through the same service methods; the app's lifespan runs the MCP
    # session manager (billhound.mcp_server). BILLHOUND_MCP=0 leaves it out.
    mcp = MCPEndpoint(state, refuse=_error_response) if settings.mcp else None
    app = FastAPI(
        title="Billhound",
        version=__version__,
        docs_url="/api/docs",
        lifespan=(lambda _app: mcp.lifespan()) if mcp is not None else None,
    )
    app.state.billhound = state  # for tests
    app.state.mcp = mcp  # for tests: mcp.tools are the MCP tools as plain methods
    public = configured_hosts()
    # Innermost first: a request passes SimulatorWebhooks, then RequestGuard,
    # then (shared demo only) SharedDemoGuard, so a refused foreign request
    # neither counts as activity nor uses up a rate limit.
    if state.shared is not None:
        app.add_middleware(SharedDemoGuard, shared=state.shared, refuse=_error_response)
    app.add_middleware(
        RequestGuard, hosts=allowed_hosts(settings, public), trusted=public - {"*"}
    )
    app.add_middleware(SimulatorWebhooks, state=state)

    # ------------------------------------------------------- error handling --
    @app.exception_handler(PayPalError)
    async def paypal_error_handler(_req: Request, exc: PayPalError):
        body = _paypal_error_body(exc)
        return JSONResponse(status_code=body["status_code"], content=body)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_req: Request, exc: StarletteHTTPException):
        name = _ERROR_NAMES.get(exc.status_code, "HTTP_ERROR")
        return _error_response(exc.status_code, name, str(exc.detail), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_req: Request, exc: RequestValidationError):
        # Field paths and messages only: echoing `input` back would put a
        # 2,000-character note into the error toast.
        errors = [
            {"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": str(e.get("type", ""))}
            for e in exc.errors()
        ]
        return _error_response(422, "VALIDATION_ERROR", _validation_message(errors), errors=errors)

    def demo_only() -> None:
        if not settings.is_demo:
            raise HTTPException(403, "this endpoint only exists in PayPal simulator mode")

    # --------------------------------------------------------------- status --
    @app.get("/api/status")
    def status():
        # Cheap by contract: health checks and every open tab poll this, so
        # nothing here calls a model or PayPal (the AI state is what the last
        # call or the startup check recorded).
        return {
            "app": "billhound",
            "version": __version__,
            "mode": settings.mode,
            # Which PayPal the invoices live in, as the header pill names it.
            "gateway": (
                {"kind": "simulator", "label": "PayPal simulator"}
                if settings.is_demo
                else {"kind": "sandbox", "label": "PayPal sandbox"}
            ),
            "ai_provider": state.ai_name(),
            # The ACTIVE provider's model (Ollama's own, not the Anthropic setting).
            "ai_model": getattr(state.provider, "model", None) if state.provider else None,
            # Connected / unavailable (with the last error) / no key: the AI pill.
            "ai": ai_status(state.provider),
            # The second-model injection screen's model, or None (no key, or off).
            "injection_screen": state.screen.model if state.screen else None,
            "tone": state.tone,
            "autopilot": state.autopilot,
            "today": state.clock.today().isoformat(),
            "clock_offset_days": state.clock.offset_days,
            # How webhooks are checked, and the last one's sequence number:
            # the UI polls this to show a webhook-driven change within seconds.
            "webhooks": state.webhooks.status(),
            # Moves on every simulator reset, so open tabs can reload.
            "book_generation": state.book_generation,
            # None unless BILLHOUND_SHARED_DEMO=1: the ribbon, idle reset, limits.
            "shared_demo": state.shared.status() if state.shared is not None else None,
            # Where an MCP client connects (None: BILLHOUND_MCP=0).
            "mcp": mcp.status() if mcp is not None else None,
        }

    # ------------------------------------------------------------- webhooks --
    @app.post(WEBHOOK_PATH)
    async def paypal_webhook(request: Request):
        """PayPal's webhook deliveries: verified, deduped, then applied.

        Any 2xx tells PayPal the event is done; anything else makes it
        redeliver (up to 25 times over 3 days). See WebhookReceiver.
        """
        body = await _bounded_body(request)
        if body is None:
            return _error_response(
                413, "PAYLOAD_TOO_LARGE", f"a webhook event is at most {MAX_BODY_BYTES // 1024} KB"
            )
        outcome = await run_in_threadpool(state.webhooks.receive, request.headers, body)
        return JSONResponse(status_code=outcome.status_code, content=outcome.body)

    @app.get("/api/webhooks")
    def webhook_log(after: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
        """Webhook events recorded after sequence number ``after`` (the newest
        ``limit``, oldest first): what the UI fetches when the number moves."""
        latest = state.store.latest_webhook()
        return {
            "seq": latest["seq"] if latest else 0,
            "events": state.store.webhooks_after(after, limit),
        }

    # ------------------------------------------------------------- invoices --
    @app.get("/api/invoices")
    def list_invoices():
        invoices = state.refresh_invoices()
        today = state.clock.today()
        sent_stats = state.store.sent_reminder_stats()
        out = []
        for inv in invoices:
            d = state.invoice_view(inv, today)
            d["reminders_sent"] = sent_stats.get(inv.id, {}).get("count", 0)
            out.append(d)
        return {"invoices": out, "as_of": today.isoformat()}

    @app.post("/api/invoices/extract")
    def extract(req: ExtractRequest):
        result = state.extract_invoice(req.text, via="new_invoice", actor="user")
        return result.model_dump(mode="json")

    @app.post("/api/invoices", status_code=201)
    def create_invoice(req: CreateInvoiceRequest):
        inv, send_error = state.create_invoice(req.draft, send=req.send, actor="user")
        if send_error is not None:
            # The invoice exists in PayPal now. Say so, with its id, or a retry
            # of "Create & send" makes a second invoice for the same work.
            body = _paypal_error_body(send_error)
            body["message"] = (
                f"Invoice {inv.number} was created, but sending it failed: {send_error.message}. "
                "It is on your dashboard: send it from there instead of creating it again."
            )
            body["invoice"] = inv.model_dump(mode="json")
            return JSONResponse(status_code=body["status_code"], content=body)
        return inv.model_dump(mode="json")

    @app.post("/api/invoices/{invoice_id}/send")
    def send_invoice(invoice_id: str):
        inv = state.gateway.send(invoice_id)
        state.store.upsert_invoices([inv])
        state.store.log_event("invoice.sent", {"id": inv.id, "number": inv.number}, actor="user")
        return inv.model_dump(mode="json")

    @app.post("/api/invoices/{invoice_id}/cancel")
    def cancel_invoice(invoice_id: str):
        with state.chase_lock:
            state.gateway.cancel(invoice_id)
            inv = state.gateway.get(invoice_id)
            state.store.upsert_invoices([inv])
            state.store.prune_pending_reminders(invoice_id)
        state.store.log_event("invoice.cancelled", {"id": invoice_id, "number": inv.number}, actor="user")
        return inv.model_dump(mode="json")

    @app.post("/api/invoices/{invoice_id}/record-payment")
    def record_payment(invoice_id: str, req: RecordPaymentRequest):
        with state.chase_lock:  # never between a reminder's policy check and its send
            amount = req.amount
            if amount is None:
                amount = state.gateway.get(invoice_id).due_amount
            inv = state.gateway.record_payment(invoice_id, amount, method=req.method)
            state.store.upsert_invoices([inv])
            # Any payment changes the balance a pending draft quotes (a partial
            # one leaves the invoice open): drop the drafts, so the next queue
            # load writes fresh ones, or stops chasing once it is settled.
            state.store.prune_pending_reminders(invoice_id)
        state.store.log_event(
            "invoice.payment_recorded",
            {"id": invoice_id, "number": inv.number, "amount": amount, "status": inv.status},
            actor="user",
        )
        return inv.model_dump(mode="json")

    @app.delete("/api/invoices/{invoice_id}")
    def delete_draft(invoice_id: str):
        state.gateway.delete_draft(invoice_id)
        state.store.delete_invoice(invoice_id)
        state.store.log_event("invoice.draft_deleted", {"id": invoice_id}, actor="user")
        return {"ok": True}

    # ---------------------------------------------------------------- chase --
    @app.get("/api/chase/count")
    def chase_count():
        """Queue size WITHOUT drafting anything — safe for badges/polling."""
        plan, _, _ = state.chase_plan(state.clock.today())
        return {"count": len(plan)}

    @app.get("/api/chase/queue")
    def chase_queue():
        # Serialized: overlapping loads (two tabs, a re-click while Claude is
        # drafting) must not both decide "no draft yet" and each write one.
        with state.chase_lock:
            today = state.clock.today()
            plan, sent_stats, held = state.chase_plan(today)
            # Drafts for invoices that left the plan (paid, cancelled,
            # snoozed...), duplicates, and drafts whose stage, day count or
            # amount moved are retired; the loop below redrafts what is due.
            current, _ = state.reconcile_pending(plan, today, actor="user")

            client_histories = {c.email: c for c in state.store.client_stats(today)}
            queue = []
            for p in plan:
                inv = p["invoice"]
                draft = current.get(inv.id)
                if draft is None:
                    draft = state.write_draft(
                        p,
                        today,
                        sent_stats=sent_stats,
                        history=client_histories.get(inv.client_email.lower()),
                        actor="user",  # drafted because the user opened the queue
                    )
                queue.append(state.chase_item(p, today, draft))
            return {
                "queue": queue,
                # Due invoices the hard cap, the frequency cap or a skip holds
                # back today, each with the date it may be chased again.
                "held": [state.chase_item(p, today) for p in held],
                "policy": dunning.policy_summary(),
                "autopilot": state.autopilot,
                "tone": state.tone,
            }

    @app.post("/api/chase/{reminder_id}/redraft")
    def redraft_reminder(reminder_id: int):
        """Discard a pending draft so the next queue load writes a fresh one
        (used after a tone change or a manual 'try again'). NOT a snooze."""
        with state.chase_lock:
            rem = state.pending_reminder(reminder_id)
            state.store.mark_reminder(reminder_id, "superseded")
        state.store.log_event(
            "reminder.redraft_requested",
            {"invoice_id": rem.invoice_id, "number": rem.invoice_number, "stage": rem.stage,
             "reminder_id": reminder_id, "tone": state.tone},
            actor="user",
        )
        return {"ok": True}

    @app.post("/api/chase/{reminder_id}/approve")
    def approve_reminder(reminder_id: int, req: Optional[ApproveRequest] = None):
        # A person's approval: state.send_reminder re-checks the policy against
        # the invoice as it is right now, under the chase lock, before sending.
        done = state.send_reminder(
            reminder_id,
            actor="user",
            via="approval",
            subject=req.subject if req else None,
            note=req.note if req else None,
        )
        nxt = done.decision.next_after_send_on
        return {
            "ok": True,
            "reminder_id": reminder_id,
            # When the frequency cap allows the next one (None: this was the last).
            "next_reminder_on": nxt.isoformat() if nxt else None,
        }

    @app.post("/api/chase/{reminder_id}/dismiss")
    def dismiss_reminder(reminder_id: int):
        """Skip this nudge: snoozes the invoice for one cooldown window.
        Only a pending draft can be skipped: rewriting a sent one would erase
        it from the frequency and max-reminder accounting."""
        with state.chase_lock:
            rem = state.pending_reminder(reminder_id)
            state.store.mark_reminder(reminder_id, "dismissed", at=state.clock.now())
        state.store.log_event(
            "reminder.dismissed",
            {"invoice_id": rem.invoice_id, "number": rem.invoice_number, "stage": rem.stage,
             "reminder_id": reminder_id, "snoozed_days": dunning.MIN_DAYS_BETWEEN_REMINDERS},
            actor="user",
        )
        return {"ok": True, "snoozed_days": dunning.MIN_DAYS_BETWEEN_REMINDERS}

    @app.post("/api/chase/run")
    def chase_run():
        """Autopilot tick: send each due invoice's pending draft (requires
        autopilot on).

        The send set comes from today's policy, not the raw table: at most one
        reminder per invoice per tick, only for invoices still in the plan,
        and only with a draft that still fits the invoice (stale drafts are
        retired for the next queue load to redraft: ``skipped_stale``).

        LOCKED GUARDRAIL: final-stage notices are never auto-sent — judged on
        the invoice's stage today, not the stage its draft was written at —
        they stay pending for explicit human approval, no matter what
        autopilot says.

        Every decision is logged as the autopilot's: each send, each failure,
        each final notice held for approval, and one summary row per tick.
        """
        if not state.autopilot:
            raise HTTPException(409, "autopilot is off — approve reminders individually")
        sent = 0
        skipped_final = 0
        errors: list[str] = []
        with state.chase_lock:
            today = state.clock.today()
            plan, _, _ = state.chase_plan(today)
            current, skipped_stale = state.reconcile_pending(plan, today, actor="autopilot")
            for p in plan:  # most urgent first
                rem = current.get(p["invoice"].id)
                if rem is None:
                    continue
                facts = {"invoice_id": rem.invoice_id, "number": rem.invoice_number,
                         "stage": p["stage"], "reminder_id": rem.id}
                if p["stage"] == "final" or rem.stage == "final":
                    skipped_final += 1
                    state.store.log_event("autopilot.held_final", facts, actor="autopilot")
                    continue
                try:
                    state.gateway.remind(rem.invoice_id, rem.subject, rem.note)
                except PayPalError as exc:
                    # Stays pending for manual approval/retry — a failed send must
                    # never silently vanish (e.g. PayPal's 2-reminders/day cap).
                    errors.append(f"{rem.invoice_number}: {exc.message}")
                    state.store.log_event(
                        "reminder.error",
                        {**facts, "stage": rem.stage, "error": exc.message, "via": "autopilot"},
                        actor="autopilot",
                    )
                    continue
                state.store.mark_reminder(rem.id, "sent", sent=True, at=state.clock.now())
                state.store.log_event(
                    "reminder.sent",
                    {**facts, "stage": rem.stage, "via": "autopilot", "source": rem.source},
                    actor="autopilot",
                )
                sent += 1
            state.store.log_event(
                "autopilot.run",
                {"sent": sent, "skipped_final": skipped_final, "skipped_stale": skipped_stale,
                 "errors": len(errors)},
                actor="autopilot",
            )
        return {
            "ok": True,
            "sent": sent,
            "skipped_final": skipped_final,
            "skipped_stale": skipped_stale,
            "errors": errors,
        }

    # -------------------------------------------------------------- clients --
    @app.get("/api/clients")
    def clients():
        state.refresh_invoices()
        return {
            "clients": [c.model_dump(mode="json") for c in state.store.client_stats(state.clock.today())]
        }

    # ----------------------------------------------------------- scoreboard --
    @app.get("/api/scoreboard")
    def scoreboard_view():
        """Who still owes what: one row per client (outstanding, overdue, paid
        in the last 30 days, lateness, grade, next action) and the totals.

        Same money rules as /api/stats and the same policy verdicts as the
        chase queue, read from the gateway like /api/clients. Unlike the chase
        queue it drafts nothing, so opening the page costs no AI call.
        """
        today = state.clock.today()
        invoices = state.refresh_invoices()
        board = scoreboard.build(
            invoices,
            state.store.client_stats(today),
            state.store.sent_reminder_stats(),
            today,
            skipped=state.store.dismissed_stamps(),
        )
        return {
            **board,
            "mode": settings.mode,
            # Which PayPal the figures come from, as the header pill names it.
            "gateway": "simulator" if settings.is_demo else "sandbox",
        }

    # ---------------------------------------------------------------- stats --
    @app.get("/api/stats")
    def stats():
        state.refresh_invoices()
        return state.store.stats(state.clock.today())

    @app.get("/api/brief")
    def brief(force: bool = False):
        b, _fresh = state.brief(force=force, actor="user")  # the user opened (or regenerated) it
        return b.model_dump(mode="json")

    # -------------------------------------------------------------- command --
    @app.post("/api/command")
    def command(req: CommandRequest):
        route = skills.route_command(state.provider, req.text)
        intent = route.get("intent", "unknown")
        payload: dict = {"intent": intent, "reply": route.get("reply", "")}
        if route.get("telemetry"):  # the keyword router couldn't tell, so the AI was asked
            payload["telemetry"] = route["telemetry"]
            state.store.log_event(
                "command.routed",
                {"intent": intent, "source": route["telemetry"]["source"],
                 "ai": {k: v for k, v in route["telemetry"].items() if k != "details"}},
                actor="user",
            )
        if intent == "create_invoice":
            result = state.extract_invoice(req.text, via="command", actor="user")
            payload["extract"] = result.model_dump(mode="json")
        elif intent == "chase_overdue":
            payload["go_to"] = "chase"
        elif intent == "show_status":
            state.refresh_invoices()  # the same live numbers /api/stats shows
            payload["stats"] = state.store.stats(state.clock.today())
        return payload

    # ------------------------------------------------------------- settings --
    @app.post("/api/settings")
    def update_settings(req: SettingsRequest):
        changed: dict = {}
        if req.tone is not None:
            if req.tone not in TONES:
                raise HTTPException(422, f"tone must be one of {TONES}")
            if req.tone != state.tone:
                changed["tone"] = req.tone
            state.store.set_kv("tone", req.tone)
        if req.autopilot is not None:
            if req.autopilot != state.autopilot:
                changed["autopilot"] = req.autopilot
            state.store.set_kv("autopilot", "1" if req.autopilot else "0")
        if changed:
            state.store.log_event("settings.changed", changed, actor="user")
        return {"tone": state.tone, "autopilot": state.autopilot}

    @app.get("/api/events")
    def events(limit: int = Query(30, ge=1)):
        # ge=1: SQLite reads a negative LIMIT as "no limit" (the whole log).
        return {"events": state.store.recent_events(min(limit, 200))}

    @app.get("/api/activity")
    def activity(limit: int = Query(500, ge=1), actor: Optional[str] = None):
        """The agent's audit trail, newest first: every logged action with its
        virtual-clock time (``ts``), wall-clock time (``recorded_at``), actor
        and invoice. The Activity page's grid sorts, filters, groups by actor
        and exports these rows."""
        if actor is not None and actor not in ACTORS:
            raise HTTPException(422, f"actor must be one of {', '.join(ACTORS)}")
        numbers = {inv.id: inv.number for inv in state.store.all_invoices()}
        rows = state.store.activity(min(limit, 2000), actor=actor)
        for row in rows:
            number = row["payload"].get("number")
            row["invoice_number"] = (
                str(number) if number else numbers.get(row["invoice_id"], row["invoice_id"])
            )
        return {
            "events": rows,
            "actors": list(ACTORS),
            "mode": settings.mode,
            "today": state.clock.today().isoformat(),
            "clock_offset_days": state.clock.offset_days,
        }

    # ----------------------------------------------------------- demo tools --
    @app.post("/api/demo/simulate")
    def demo_simulate(req: SimulateRequest):
        """What happens on PayPal's side: the client pays, or the merchant
        refunds there. The simulator then sends the matching webhook."""
        demo_only()
        gw = state.gateway
        assert isinstance(gw, MockPayPal)
        fraction = max(0.01, min(1.0, req.fraction if req.action == "partial" else 1.0))
        with state.chase_lock:
            if req.action == "refund":
                inv = gw.simulate_refund(req.invoice_id)
            else:
                inv = gw.simulate_client_payment(req.invoice_id, fraction)
            state.store.upsert_invoices([inv])
            state.store.prune_pending_reminders(inv.id)  # any payment: see record_payment
        if req.action == "refund":
            state.store.log_event("demo.refunded", {"id": inv.id, "number": inv.number}, actor="simulator")
        else:
            state.store.log_event(
                "demo.client_paid",
                {"id": inv.id, "number": inv.number, "fraction": fraction, "status": inv.status},
                actor="simulator",
            )
        return inv.model_dump(mode="json")

    @app.post("/api/demo/advance")
    def demo_advance(req: AdvanceRequest):
        demo_only()
        return state.advance_clock(req.days, actor="user")

    @app.post("/api/demo/reset")
    def demo_reset():
        demo_only()
        n = state.reset_demo_book(actor="user", reason="manual")
        return {"ok": True, "seeded": n, "book_generation": state.book_generation}

    # ------------------------------------------------------------------ MCP --
    if mcp is not None:
        # Exactly /mcp (no redirect, no catch-all): an ASGI app, so every
        # method reaches it and it answers what it does not serve with 405.
        app.add_route(MCP_PATH, mcp, include_in_schema=False)

    # --------------------------------------------------------------- static --
    if WEB_DIR.is_dir():
        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

        app.mount("/assets", RevalidatingStaticFiles(directory=WEB_DIR), name="assets")

    return app
