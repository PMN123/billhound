"""`billhound-smoke` — the sandbox proof pack.

Runs the PayPal Invoicing v2 lifecycle Billhound relies on, end to end, and
prints an API trace a judge can read, one line per API call:

    create -> send -> note -> remind -> state -> cancel

``note`` writes the reminder text into the invoice's own ``detail.note`` with
the full-replacement PUT (PayPal's ``/remind`` email ignores custom text),
``state`` reads the invoice back to prove the text landed, and ``cancel`` is
skipped with ``--keep``.

Design rules:
- Same gateway the app would pick (``load_dotenv`` + ``load_settings``): the
  real sandbox client when PAYPAL_CLIENT_ID / PAYPAL_CLIENT_SECRET are set,
  otherwise the in-process PayPal simulator. The output names the mode.
- No PayPal logic lives here. Each step is the gateway call the API layer
  makes, notably ``gateway.remind(id, subject, note)``: in sandbox mode that is
  SandboxPayPal's GET + full-replacement PUT of ``detail.note``, then
  ``POST /remind``.
- Sandbox calls are traced by wrapping the client's ``httpx`` transport, so
  every real HTTP exchange shows up (method, path, status, PayPal-Debug-Id and
  the key response fields). Request headers and the access token are never
  recorded. Simulator calls are traced per gateway call and read SIMULATED.
- The first failure stops the run and is reported with PayPal's error body,
  including a note PUT that ``remind()`` deliberately treats as best effort.

Exit codes: 0 every step passed, 1 a PayPal call or a check failed, 2 usage
or configuration error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

import httpx

from .. import __version__
from ..config import Settings, load_dotenv, load_settings
from ..core.clock import Clock
from ..core.models import (
    STATUS_CANCELLED,
    Invoice,
    InvoiceDraftInput,
    InvoiceItem,
    fmt_money,
    money,
    money_text,
)
from ..paypal.base import PayPalError, PayPalGateway
from ..paypal.mock import MockPayPal

#: PayPal's own sample recipient from the Invoicing v2 API reference, on the
#: reserved example.com domain: nobody real can ever receive the test invoice.
DEFAULT_RECIPIENT = "bill-me@example.com"
DEFAULT_AMOUNT = "1.00"
CURRENCY = "USD"

#: The draft's own note; the full-replacement PUT keeps it below the reminder.
ORIGINAL_NOTE = "Billhound sandbox smoke-test invoice (safe to ignore)."

SIMULATED = "SIMULATED"
SKIPPED = "SKIPPED"
NETWORK_ERROR = "NETWORK_ERROR"

STEPS = ("create", "send", "note", "remind", "state", "cancel")

_TOKEN_PATH = "/v1/oauth2/token"
_INVOICES_PATH = "/v2/invoicing/invoices"


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _invoice_path(invoice_id: str, suffix: str = "") -> str:
    """The PayPal endpoint a simulator call stands in for (trace label only)."""
    return f"{_INVOICES_PATH}/{invoice_id}{suffix}"


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


# -------------------------------------------------------------------- trace --
@dataclass
class Call:
    """One trace line: a PayPal API call, or its simulator twin."""

    step: str
    method: str
    path: str
    status: int | str  # HTTP status code, or SIMULATED / SKIPPED / NETWORK_ERROR
    ok: bool = True
    query: str = ""
    fields: dict[str, Any] = field(default_factory=dict)
    debug_id: str = ""
    ms: Optional[int] = None
    error: Optional[dict] = None
    info: str = ""
    n: int = 0

    @property
    def target(self) -> str:
        return f"{self.method} {self.path}" + (f"?{self.query}" if self.query else "")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n": self.n,
            "step": self.step,
            "method": self.method,
            "path": self.path,
            "status": self.status,
            "ok": self.ok,
            "fields": self.fields,
        }
        for key in ("query", "debug_id", "ms", "error", "info"):
            value = getattr(self, key)
            if value not in ("", None):
                out[key] = value
        return out


class Trace:
    """Ordered record of every call one smoke run makes."""

    def __init__(
        self, *, simulated: bool, on_call: Optional[Callable[[Call], None]] = None
    ) -> None:
        self.simulated = simulated
        self.step = ""
        self.calls: list[Call] = []
        self.links: dict[str, str] = {}
        self._on_call = on_call

    def add(self, call: Call) -> Call:
        call.n = len(self.calls) + 1
        self.calls.append(call)
        if self._on_call is not None:
            self._on_call(call)
        return call

    def label(self, path: str) -> str:
        """Step name for an HTTP call made while ``self.step`` is running."""
        if path == _TOKEN_PATH:
            return "auth"
        if self.step == "remind" and not path.endswith("/remind"):
            # SandboxPayPal.remind() first writes the message into detail.note
            # (GET the invoice, then the full-replacement PUT) and only then
            # POSTs /remind: those first calls are the note step.
            return "note"
        return self.step

    def first_failure(self, since: int = 0) -> Optional[Call]:
        """First failed call from index ``since`` on that was not retried.

        The sandbox client replays a request once after refreshing its token
        on a 401; only the replay's outcome counts.
        """
        window = self.calls[since:]
        for i, call in enumerate(window):
            if call.ok:
                continue
            if not any(
                (later.method, later.path) == (call.method, call.path)
                for later in window[i + 1 :]
            ):
                return call
        return None

    def remember_links(self, body: Any) -> None:
        metadata = _as_dict(_as_dict(_as_dict(body).get("detail")).get("metadata"))
        for key, name in (
            ("recipient_view_url", "client_view"),
            ("invoicer_view_url", "merchant_view"),
        ):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                self.links[name] = value


def _response_fields(body: Any) -> dict[str, Any]:
    """Key fields of an Invoicing v2 reply: an invoice, a link or a number."""
    body = _as_dict(body)
    detail = _as_dict(body.get("detail"))
    metadata = _as_dict(detail.get("metadata"))
    fields = {
        "id": body.get("id"),
        "number": detail.get("invoice_number") or body.get("invoice_number"),
        "status": body.get("status"),
        "link": body.get("href") or metadata.get("recipient_view_url"),
        "note": detail.get("note"),
    }
    return {key: value for key, value in fields.items() if value}


def _sent_keys(request: httpx.Request) -> list[str]:
    """Top-level keys of a JSON request body: what a full-replacement PUT sent."""
    try:
        payload = json.loads(request.content or b"null")
    except ValueError:
        return []
    return list(payload) if isinstance(payload, dict) else []


class TracingTransport(httpx.BaseTransport):
    """``httpx`` transport wrapper that records each exchange in a :class:`Trace`.

    Keeps the method, path, query, status, ``PayPal-Debug-Id`` and a few key
    response fields; never request headers (they carry the client credentials
    and the bearer token) and never the access token in the OAuth reply. The
    default inner transport is a direct ``httpx.HTTPTransport`` (proxy env
    variables are not applied).
    """

    def __init__(self, trace: Trace, inner: Optional[httpx.BaseTransport] = None) -> None:
        self._trace = trace
        self._inner = inner if inner is not None else httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        query = request.url.query.decode("ascii", "replace")
        started = time.perf_counter()
        try:
            response = self._inner.handle_request(request)
            try:
                response.read()  # buffer the body for the trace; httpx reuses it
            except BaseException:
                response.close()
                raise
        except httpx.HTTPError as exc:
            self._trace.add(
                Call(
                    step=self._trace.label(path),
                    method=request.method,
                    path=path,
                    query=query,
                    status=NETWORK_ERROR,
                    ok=False,
                    ms=_ms_since(started),
                    error={"error": NETWORK_ERROR, "message": str(exc) or type(exc).__name__},
                )
            )
            raise
        self._trace.add(self._describe(request, response, path, query, _ms_since(started)))
        return response

    def close(self) -> None:
        self._inner.close()

    def _describe(
        self, request: httpx.Request, response: httpx.Response, path: str, query: str, ms: int
    ) -> Call:
        ok = 200 <= response.status_code < 300
        try:
            body: Any = response.json() if response.content else None
        except ValueError:
            body = None
        call = Call(
            step=self._trace.label(path),
            method=request.method,
            path=path,
            query=query,
            status=response.status_code,
            ok=ok,
            debug_id=response.headers.get("paypal-debug-id", ""),
            ms=ms,
        )
        if not ok:
            call.error = body if isinstance(body, dict) else {"text": response.text[:500]}
        elif path == _TOKEN_PATH:
            call.fields = {
                "token": "issued (redacted)",
                "expires_in": _as_dict(body).get("expires_in"),
            }
        else:
            call.fields = _response_fields(body)
            if request.method == "PUT":
                call.fields["sent"] = _sent_keys(request)
            self._trace.remember_links(body)
        return call


# ------------------------------------------------------------------ the run --
class SmokeFailure(Exception):
    """The first failed step, with what the report needs to explain it."""

    def __init__(
        self, step: str, message: str, *, call: Optional[Call] = None, error: Any = None
    ) -> None:
        super().__init__(message)
        self.step = step
        self.message = message
        self.call = call
        self.error = error

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"step": self.step, "message": self.message}
        if self.call is not None:
            out.update(method=self.call.method, path=self.call.path, status=self.call.status)
            if self.call.debug_id:
                out["debug_id"] = self.call.debug_id
        if self.error is not None:
            out["error"] = self.error
        return out


def build_gateway(
    settings: Settings,
    trace: Trace,
    workdir: Path,
    transport: Optional[httpx.BaseTransport] = None,
) -> PayPalGateway:
    """The gateway the app would use for ``settings``, with tracing attached.

    The simulator gets a throwaway, unseeded database in ``workdir``, never
    the app's own ``BILLHOUND_DB``. ``transport`` replaces the real HTTP
    transport under the tracer (tests inject ``httpx.MockTransport``).
    """
    if settings.is_demo:
        return MockPayPal(workdir / "simulator.db", Clock())
    from ..paypal.client import SandboxPayPal

    return SandboxPayPal(
        client_id=settings.paypal_client_id,
        client_secret=settings.paypal_client_secret,
        api_base=settings.paypal_api_base,
        transport=TracingTransport(trace, transport),
    )


def _invoice_fields(result: Any) -> dict[str, Any]:
    if not isinstance(result, Invoice):
        return {}
    fields = {
        "id": result.id,
        "number": result.number,
        "status": result.status,
        "link": result.pay_link,
        "note": result.note,
    }
    return {key: value for key, value in fields.items() if value}


def _invoice_summary(invoice: Invoice) -> dict[str, Any]:
    return invoice.model_dump(
        mode="json",
        include={"id", "number", "status", "total", "currency", "due_date", "pay_link", "note"},
    )


def _step(trace: Trace, name: str, method: str, path: str, action: Callable[[], Any]) -> Any:
    """Run one gateway call as step ``name``; raise SmokeFailure if it failed.

    Sandbox calls are traced by the transport; a simulator call becomes one
    SIMULATED line, with ``method`` and ``path`` naming the PayPal endpoint it
    stands in for.
    """
    trace.step = name
    since = len(trace.calls)
    try:
        result = action()
    except PayPalError as exc:
        if trace.simulated:
            trace.add(Call(name, method, path, SIMULATED, ok=False, error=exc.to_dict()))
        # The client raises on the response it just got, so the newest call is
        # the cause (none if it was a 2xx the client could not use).
        last = trace.calls[-1] if len(trace.calls) > since else None
        failed = last if last is not None and not last.ok else None
        raise SmokeFailure(
            failed.step if failed else name,
            exc.message,
            call=failed,
            error=failed.error if failed and failed.error else exc.to_dict(),
        ) from exc
    if trace.simulated:
        trace.add(Call(name, method, path, SIMULATED, fields=_invoice_fields(result)))
    failed = trace.first_failure(since)
    if failed is not None:
        # SandboxPayPal.remind() treats the note write as best effort so the
        # nudge still goes out; a proof run must not hide that failure.
        message = f"{failed.target} returned {failed.status}"
        paypal_message = _as_dict(failed.error).get("message")
        if paypal_message:
            message += f": {paypal_message}"
        if failed.step == "note":
            message += " (remind() treats the note write as best effort and still calls /remind)"
        raise SmokeFailure(failed.step, message, call=failed, error=failed.error)
    return result


def _add_check(report: dict, check: str, result: str, detail: str = "") -> None:
    entry = {"check": check, "result": result}
    if detail:
        entry["detail"] = detail
    report["checks"].append(entry)


def _reminder_text(invoice: Invoice, amount: str) -> tuple[str, str]:
    """A gentle reminder in Billhound's voice, time-stamped so each run's is unique."""
    due = f"on {invoice.due_date.isoformat()}" if invoice.due_date else "now"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    price = money_text(amount, CURRENCY)
    subject = f"Reminder: invoice {invoice.number} for {price}"
    note = (
        f"Hi, a friendly reminder from Billhound: invoice {invoice.number} for {price}"
        f" is due {due}. You can pay it right here on this invoice."
        f" (Written into detail.note by billhound-smoke at {stamp}.)"
    )
    return subject, note


def _lifecycle(
    gateway: PayPalGateway, trace: Trace, report: dict, *, amount: str, recipient: str, keep: bool
) -> None:
    draft = InvoiceDraftInput(
        client_name="Billhound smoke test",
        client_email=recipient,
        currency=CURRENCY,
        items=[InvoiceItem(name="Billhound sandbox smoke test", quantity="1", unit_amount=amount)],
        note=ORIGINAL_NOTE,
    )
    invoice = _step(trace, "create", "POST", _INVOICES_PATH, lambda: gateway.create_draft(draft))
    invoice_id = invoice.id
    report["invoice"] = _invoice_summary(invoice)

    invoice = _step(
        trace, "send", "POST", _invoice_path(invoice_id, "/send"), lambda: gateway.send(invoice_id)
    )
    report["invoice"] = _invoice_summary(invoice)

    subject, note = _reminder_text(invoice, amount)
    report["reminder"] = {"subject": subject, "note": note}
    if trace.simulated:
        trace.add(
            Call(
                "note",
                "PUT",
                _invoice_path(invoice_id),
                SKIPPED,
                info=(
                    "sandbox only: the simulator makes no HTTP calls;"
                    " with keys, remind() runs this PUT first"
                ),
            )
        )
    # The app's own call (POST /api/chase/{id}/approve). In sandbox mode this
    # is the note step (GET + full-replacement PUT) followed by POST /remind.
    _step(
        trace,
        "remind",
        "POST",
        _invoice_path(invoice_id, "/remind"),
        lambda: gateway.remind(invoice_id, subject, note),
    )

    state = _step(trace, "state", "GET", _invoice_path(invoice_id), lambda: gateway.get(invoice_id))
    report["invoice"] = _invoice_summary(state)
    if note in state.note:
        _add_check(report, "reminder text is in detail.note", "pass")
        kept = ORIGINAL_NOTE in state.note
        _add_check(report, "original note kept below the reminder", "pass" if kept else "warn")
    elif trace.simulated:
        _add_check(
            report,
            "reminder text is in detail.note",
            "skipped",
            "the simulator has no note PUT; run with sandbox keys to prove it",
        )
    else:
        raise SmokeFailure(
            "state",
            "detail.note does not contain the reminder text after the PUT",
            error={"expected": note, "detail.note": state.note},
        )

    if keep:
        return
    _step(
        trace,
        "cancel",
        "POST",
        _invoice_path(invoice_id, "/cancel"),
        lambda: gateway.cancel(invoice_id),
    )
    # Read it back, as the app's cancel endpoint does.
    final = _step(
        trace, "cancel", "GET", _invoice_path(invoice_id), lambda: gateway.get(invoice_id)
    )
    report["invoice"] = _invoice_summary(final)
    if final.status != STATUS_CANCELLED:
        raise SmokeFailure(
            "cancel", f"invoice is {final.status} after /cancel, expected {STATUS_CANCELLED}"
        )
    _add_check(report, "invoice is CANCELLED", "pass")


def _mask(value: str) -> str:
    return f"{value[:4]}...{value[-4:]}" if len(value) > 12 else "****"


def run(
    settings: Settings,
    *,
    amount: str = DEFAULT_AMOUNT,
    recipient: str = DEFAULT_RECIPIENT,
    keep: bool = False,
    on_start: Optional[Callable[[dict], None]] = None,
    on_call: Optional[Callable[[Call], None]] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> dict[str, Any]:
    """Run the lifecycle once and return the JSON-ready report (``ok`` = passed)."""
    simulated = settings.is_demo
    report: dict[str, Any] = {
        "tool": "billhound-smoke",
        "version": __version__,
        "mode": "simulator" if simulated else "sandbox",
        "gateway": (
            "in-process PayPal simulator (no network, no keys)"
            if simulated
            else f"PayPal sandbox at {settings.paypal_api_base}"
            f" (client id {_mask(settings.paypal_client_id)})"
        ),
        "api_base": None if simulated else settings.paypal_api_base,
        "amount": amount,
        "currency": CURRENCY,
        "recipient_email": recipient,
        "keep": keep,
        "ok": False,
        "failure": None,
        "invoice": None,
        "reminder": None,
        "checks": [],
        "links": {},
        "calls": [],
    }
    if on_start is not None:
        on_start(report)
    trace = Trace(simulated=simulated, on_call=on_call)
    with tempfile.TemporaryDirectory(prefix="billhound-smoke-") as workdir:
        gateway = build_gateway(settings, trace, Path(workdir), transport)
        try:
            _lifecycle(gateway, trace, report, amount=amount, recipient=recipient, keep=keep)
            report["ok"] = True
        except SmokeFailure as failure:
            report["failure"] = failure.to_dict()
        finally:
            close = getattr(gateway, "close", None)
            if callable(close):
                close()
    links = dict(trace.links)
    pay_link = (report["invoice"] or {}).get("pay_link")
    if pay_link and "client_view" not in links:
        links["client_view"] = pay_link
    report["links"] = {k: links[k] for k in ("client_view", "merchant_view") if k in links}
    report["calls"] = [call.to_dict() for call in trace.calls]
    return report


# ------------------------------------------------------------------ output --
def _brief(value: Any, limit: int = 60) -> str:
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    text = str(value)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return json.dumps(text) if (not text or any(c.isspace() for c in text)) else text


class _TextTrace:
    """Human-readable output: a header, one line per call as it happens, a verdict."""

    def __init__(self, out: TextIO) -> None:
        self._out = out
        self._links_shown: set[str] = set()

    def _print(self, text: str = "") -> None:
        print(text, file=self._out, flush=True)

    def start(self, report: dict[str, Any]) -> None:
        self._print(
            f"billhound-smoke {report['version']} - PayPal Invoicing v2 lifecycle: "
            + " -> ".join(STEPS)
        )
        if report["mode"] == "simulator":
            self._print(
                "  mode     SIMULATOR - in-process PayPal simulator: no network, no keys,"
                " every status reads SIMULATED"
            )
            self._print(
                "           set PAYPAL_CLIENT_ID and PAYPAL_CLIENT_SECRET (env or .env)"
                " to run it against the real PayPal sandbox"
            )
        else:
            self._print(f"  mode     SANDBOX - real API calls to {report['gateway']}")
        end = (
            "kept open at the end (--keep)"
            if report["keep"]
            else "cancelled at the end (--keep leaves it open)"
        )
        self._print(
            f"  invoice  {report['amount']} {report['currency']} to"
            f" {report['recipient_email']}, {end}"
        )
        self._print()
        self._print(f"  {'step':<8}{'call':<60} {'status':<9} key response fields")

    def call(self, call: Call) -> None:
        fields = dict(call.fields)
        if fields.get("id") and fields["id"] in call.path:
            fields.pop("id")
            fields.pop("number", None)
        link = fields.get("link")
        if link in self._links_shown:
            fields.pop("link")
        elif link:
            self._links_shown.add(link)
        if "note" in fields and call.method != "PUT" and call.step != "state":
            fields.pop("note")
        parts = [f"{key}={_brief(value)}" for key, value in fields.items()]
        if call.error:
            name = call.error.get("name") or call.error.get("error") or "see below"
            parts.append(f"error={_brief(name)}")
        if call.debug_id:
            parts.append(f"debug_id={call.debug_id}")
        if call.info:
            parts.append(f"({call.info})")
        line = f"  {call.step:<8}{call.target:<60} {call.status!s:<9} {' '.join(parts)}"
        self._print(line.rstrip())

    def finish(self, report: dict[str, Any]) -> None:
        self._print()
        for check in report["checks"]:
            detail = f" ({check['detail']})" if check.get("detail") else ""
            self._print(f"  check    {check['result'].upper():<9}{check['check']}{detail}")
        self._print()
        calls = sum(1 for call in report["calls"] if call["status"] != SKIPPED)
        kind = "simulated PayPal calls" if report["mode"] == "simulator" else "PayPal API calls"
        failure = report["failure"]
        if failure is None:
            self._print(f"PASS  {calls} {kind}, no failures")
        else:
            where = (
                f": {failure['method']} {failure['path']} -> {failure['status']}"
                if "method" in failure
                else ""
            )
            self._print(f"FAIL  at step {failure['step']}{where}")
            self._print(f"      {failure['message']}")
            if failure.get("error") is not None:
                status = failure.get("status")
                label = (
                    "PayPal error body"
                    if isinstance(status, int)
                    else "simulator error" if status == SIMULATED else "details"
                )
                self._print(f"      {label}:")
                for line in json.dumps(failure["error"], indent=2).splitlines():
                    self._print(f"        {line}")
        invoice = report["invoice"]
        if invoice:
            if failure is not None:
                tail = "  (left as-is for inspection)"
            elif report["keep"]:
                tail = "  (kept open: --keep)"
            else:
                tail = ""
            self._print(
                f"  invoice  {invoice['id']}  #{invoice['number']}  {invoice['status']}"
                f"  {invoice['total']} {invoice['currency']}{tail}"
            )
        for name, url in report["links"].items():
            self._print(f"  {name.replace('_', ' '):<15}{url}")


# --------------------------------------------------------------------- CLI --
def _amount(value: str) -> str:
    try:
        amount = money(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a money amount: {value!r}") from None
    if amount <= 0:
        raise argparse.ArgumentTypeError(f"amount must be positive, got {value!r}")
    return fmt_money(amount)


def _email(value: str) -> str:
    email = value.strip()
    local, at, domain = email.partition("@")
    if not (local and at and "." in domain) or any(c.isspace() for c in email):
        raise argparse.ArgumentTypeError(f"not an email address: {value!r}")
    return email


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="billhound-smoke",
        description=(
            "Prove the PayPal Invoicing v2 lifecycle Billhound relies on: create -> send ->"
            " write the reminder into detail.note (full-replacement PUT) -> remind -> read"
            " it back -> cancel, printing one trace line per API call. Runs against the"
            " real PayPal sandbox when PAYPAL_CLIENT_ID and PAYPAL_CLIENT_SECRET are set"
            " (env or .env), otherwise against the in-process PayPal simulator."
        ),
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="leave the invoice open instead of cancelling it (e.g. to screenshot it)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print one machine-readable JSON report instead of the text trace",
    )
    parser.add_argument(
        "--amount",
        type=_amount,
        default=DEFAULT_AMOUNT,
        help=f"invoice amount in {CURRENCY} (default {DEFAULT_AMOUNT})",
    )
    parser.add_argument(
        "--recipient-email",
        type=_email,
        default=DEFAULT_RECIPIENT,
        help=(
            f"who the invoice is sent to (default {DEFAULT_RECIPIENT}, PayPal's own sample"
            " address); use your sandbox personal account's email to see it as the client"
        ),
    )
    return parser


def main(
    argv: Optional[list[str]] = None, *, transport: Optional[httpx.BaseTransport] = None
) -> int:
    args = _parser().parse_args(argv)
    load_dotenv()
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"billhound-smoke: {exc}", file=sys.stderr)
        return 2
    text = None if args.json else _TextTrace(sys.stdout)
    try:
        report = run(
            settings,
            amount=args.amount,
            recipient=args.recipient_email,
            keep=args.keep,
            on_start=text.start if text else None,
            on_call=text.call if text else None,
            transport=transport,
        )
        if text:
            text.finish(report)
        else:
            print(json.dumps(report, indent=2))
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader went away (e.g. `| head`): silence Python's exit-time flush.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
