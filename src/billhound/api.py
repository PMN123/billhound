"""FastAPI application: the integration layer.

Wiring rules:
- The gateway (real sandbox or mock) is the source of truth for invoices;
  the store holds a normalized cache plus everything PayPal doesn't know
  about (reminder history, events, settings, the demo clock offset).
- AI failures NEVER surface as HTTP errors: ai.skills falls back
  deterministically and tags results with `source` so the UI can say which
  brain produced them.
- Demo-only endpoints hard-fail outside demo mode.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .ai.provider import pick_provider
from .ai import skills
from .config import Settings, MODE_DEMO
from .core import dunning
from .core.clock import Clock
from .core.models import InvoiceDraftInput, TONES
from .core.store import Store
from .paypal.base import PayPalError, PayPalGateway
from .paypal.mock import MockPayPal
from .paypal.seed import seed_demo_data

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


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
    action: str = "pay"  # pay | partial
    fraction: float = 1.0


class AdvanceRequest(BaseModel):
    days: int = Field(ge=1, le=120)


# ---------------------------------------------------------------- app state --
class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        offset = int(self.store.get_kv("clock_offset_days", "0") or 0)
        self.clock = Clock(offset if settings.is_demo else 0)
        self.provider = pick_provider(settings)
        self.gateway: PayPalGateway = self._build_gateway()

    def _build_gateway(self) -> PayPalGateway:
        if self.settings.is_demo:
            gw = MockPayPal(self.settings.db_path, self.clock)
            if self.store.get_kv("demo_seeded") != "1":
                n = seed_demo_data(gw, self.clock)
                self.store.set_kv("demo_seeded", "1")
                self.store.log_event("demo.seeded", {"count": n})
            return gw
        from .paypal.client import SandboxPayPal

        return SandboxPayPal(
            client_id=self.settings.paypal_client_id,
            client_secret=self.settings.paypal_client_secret,
            api_base=self.settings.paypal_api_base,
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
        self.store.replace_all_invoices(invoices)
        return invoices

    def ai_name(self) -> str:
        return self.provider.name if self.provider else "deterministic"


def create_app(settings: Settings) -> FastAPI:
    state = AppState(settings)
    app = FastAPI(title="Billhound", version=__version__, docs_url="/api/docs")
    app.state.billhound = state  # for tests

    # ------------------------------------------------------- error handling --
    @app.exception_handler(PayPalError)
    async def paypal_error_handler(_req: Request, exc: PayPalError):
        status = exc.status_code if 400 <= exc.status_code < 600 else 502
        return JSONResponse(status_code=status, content=exc.to_dict())

    def demo_only() -> None:
        if not settings.is_demo:
            raise HTTPException(403, "this endpoint only exists in demo mode")

    # --------------------------------------------------------------- status --
    @app.get("/api/status")
    def status():
        return {
            "app": "billhound",
            "version": __version__,
            "mode": settings.mode,
            "ai_provider": state.ai_name(),
            "ai_model": settings.ai_model if state.provider else None,
            "tone": state.tone,
            "autopilot": state.autopilot,
            "today": state.clock.today().isoformat(),
            "clock_offset_days": state.clock.offset_days,
        }

    # ------------------------------------------------------------- invoices --
    @app.get("/api/invoices")
    def list_invoices():
        invoices = state.refresh_invoices()
        today = state.clock.today()
        sent_stats = state.store.sent_reminder_stats()
        out = []
        for inv in invoices:
            d = inv.model_dump(mode="json")
            d["days_overdue"] = inv.days_overdue(today)
            d["reminders_sent"] = sent_stats.get(inv.id, {}).get("count", 0)
            out.append(d)
        return {"invoices": out, "as_of": today.isoformat()}

    @app.post("/api/invoices/extract")
    def extract(req: ExtractRequest):
        result = skills.extract_invoice(state.provider, req.text, today=state.clock.today())
        state.store.log_event("extract", {"source": result.source, "confidence": result.confidence})
        return result.model_dump(mode="json")

    @app.post("/api/invoices", status_code=201)
    def create_invoice(req: CreateInvoiceRequest):
        inv = state.gateway.create_draft(req.draft)
        if req.send:
            inv = state.gateway.send(inv.id)
        state.store.upsert_invoices([inv])
        state.store.log_event(
            "invoice.created",
            {"id": inv.id, "number": inv.number, "total": inv.total, "sent": req.send},
        )
        return inv.model_dump(mode="json")

    @app.post("/api/invoices/{invoice_id}/send")
    def send_invoice(invoice_id: str):
        inv = state.gateway.send(invoice_id)
        state.store.upsert_invoices([inv])
        state.store.log_event("invoice.sent", {"id": inv.id})
        return inv.model_dump(mode="json")

    @app.post("/api/invoices/{invoice_id}/cancel")
    def cancel_invoice(invoice_id: str):
        state.gateway.cancel(invoice_id)
        inv = state.gateway.get(invoice_id)
        state.store.upsert_invoices([inv])
        state.store.prune_pending_reminders(invoice_id)
        state.store.log_event("invoice.cancelled", {"id": invoice_id})
        return inv.model_dump(mode="json")

    @app.post("/api/invoices/{invoice_id}/record-payment")
    def record_payment(invoice_id: str, req: RecordPaymentRequest):
        amount = req.amount
        if amount is None:
            amount = state.gateway.get(invoice_id).due_amount
        inv = state.gateway.record_payment(invoice_id, amount, method=req.method)
        state.store.upsert_invoices([inv])
        if not inv.is_open:
            state.store.prune_pending_reminders(invoice_id)
        state.store.log_event("invoice.payment_recorded", {"id": invoice_id, "amount": amount})
        return inv.model_dump(mode="json")

    @app.delete("/api/invoices/{invoice_id}")
    def delete_draft(invoice_id: str):
        state.gateway.delete_draft(invoice_id)
        state.store.delete_invoice(invoice_id)
        state.store.log_event("invoice.draft_deleted", {"id": invoice_id})
        return {"ok": True}

    # ---------------------------------------------------------------- chase --
    def _chase_plan(today) -> tuple[list, dict]:
        """The invoices needing a nudge now (policy + per-invoice snooze).

        A reminder the user explicitly dismissed ("Skip") snoozes its invoice
        for one cooldown window; a superseded draft (redraft, stage change,
        left the plan) has no such effect.
        """
        invoices = state.refresh_invoices()
        sent_stats = state.store.sent_reminder_stats()
        plan = dunning.build_chase_queue(invoices, sent_stats, today)
        filtered = []
        for p in plan:
            last = state.store.last_reminder_for(p["invoice"].id)
            if last is not None and last.status == "dismissed":
                snoozed_on = last.sent_at or last.created_at
                if snoozed_on is not None:
                    quiet_days = (today - snoozed_on.date()).days
                    if quiet_days < dunning.MIN_DAYS_BETWEEN_REMINDERS:
                        continue
            filtered.append(p)
        return filtered, sent_stats

    @app.get("/api/chase/count")
    def chase_count():
        """Queue size WITHOUT drafting anything — safe for badges/polling."""
        plan, _ = _chase_plan(state.clock.today())
        return {"count": len(plan)}

    @app.get("/api/chase/queue")
    def chase_queue():
        today = state.clock.today()
        plan, sent_stats = _chase_plan(today)

        # Retire pending drafts for invoices that no longer need chasing
        # (paid, cancelled, snoozed...). "superseded", not "dismissed" — this
        # is housekeeping, never a user snooze.
        plan_ids = {p["invoice"].id for p in plan}
        for pending in state.store.reminders_by_status("pending"):
            if pending.invoice_id not in plan_ids:
                state.store.mark_reminder(pending.id, "superseded")

        client_histories = {c.email: c for c in state.store.client_stats(today)}
        queue = []
        for p in plan:
            inv = p["invoice"]
            existing = state.store.reminders_for(inv.id, status="pending")
            draft = existing[-1] if existing else None
            if draft is not None and draft.stage != p["stage"]:
                # The invoice escalated past this draft (e.g. firm -> final):
                # a stale softer message would undercut the policy. Redraft.
                state.store.mark_reminder(draft.id, "superseded")
                draft = None
            if draft is None:
                history = client_histories.get(inv.client_email.lower())
                draft = skills.draft_reminder(
                    state.provider,
                    invoice=inv,
                    stage=p["stage"],
                    tone=state.tone,
                    client_stats=history,
                    prior_reminders=sent_stats.get(inv.id, {}).get("count", 0),
                    today=today,
                )
                draft.created_at = state.clock.now()
                draft = state.store.add_reminder(draft)
            queue.append(
                {
                    "reminder": draft.model_dump(mode="json"),
                    "invoice": {
                        **inv.model_dump(mode="json"),
                        "days_overdue": inv.days_overdue(today),
                    },
                    "stage": p["stage"],
                    "reason": p["reason"],
                }
            )
        return {"queue": queue, "autopilot": state.autopilot, "tone": state.tone}

    @app.post("/api/chase/{reminder_id}/redraft")
    def redraft_reminder(reminder_id: int):
        """Discard a pending draft so the next queue load writes a fresh one
        (used after a tone change or a manual 'try again'). NOT a snooze."""
        rem = state.store.get_reminder(reminder_id)
        if rem is None:
            raise HTTPException(404, "reminder not found")
        if rem.status != "pending":
            raise HTTPException(409, f"reminder is already {rem.status}")
        state.store.mark_reminder(reminder_id, "superseded")
        return {"ok": True}

    @app.post("/api/chase/{reminder_id}/approve")
    def approve_reminder(reminder_id: int, req: Optional[ApproveRequest] = None):
        rem = state.store.get_reminder(reminder_id)
        if rem is None:
            raise HTTPException(404, "reminder not found")
        if rem.status != "pending":
            raise HTTPException(409, f"reminder is already {rem.status}")
        if req and (req.subject or req.note):
            subject = (req.subject or rem.subject).strip() or rem.subject
            note = (req.note or rem.note).strip() or rem.note
            if (subject, note) != (rem.subject, rem.note):
                state.store.update_reminder_content(reminder_id, subject, note)
                rem.subject, rem.note = subject, note
        state.gateway.remind(rem.invoice_id, rem.subject, rem.note)
        state.store.mark_reminder(reminder_id, "sent", sent=True, at=state.clock.now())
        state.store.log_event(
            "reminder.sent",
            {"invoice_id": rem.invoice_id, "stage": rem.stage, "via": "approval"},
        )
        return {"ok": True, "reminder_id": reminder_id}

    @app.post("/api/chase/{reminder_id}/dismiss")
    def dismiss_reminder(reminder_id: int):
        """Skip this nudge: snoozes the invoice for one cooldown window."""
        rem = state.store.get_reminder(reminder_id)
        if rem is None:
            raise HTTPException(404, "reminder not found")
        state.store.mark_reminder(reminder_id, "dismissed", at=state.clock.now())
        return {"ok": True, "snoozed_days": dunning.MIN_DAYS_BETWEEN_REMINDERS}

    @app.post("/api/chase/run")
    def chase_run():
        """Autopilot tick: send pending reminders (requires autopilot on).

        LOCKED GUARDRAIL: final-stage notices are never auto-sent — they stay
        pending for explicit human approval, no matter what autopilot says.
        """
        if not state.autopilot:
            raise HTTPException(409, "autopilot is off — approve reminders individually")
        sent = 0
        skipped_final = 0
        errors: list[str] = []
        for rem in state.store.reminders_by_status("pending"):
            if rem.stage == "final":
                skipped_final += 1
                continue
            try:
                state.gateway.remind(rem.invoice_id, rem.subject, rem.note)
            except PayPalError as exc:
                # Stays pending for manual approval/retry — a failed send must
                # never silently vanish (e.g. PayPal's 2-reminders/day cap).
                errors.append(f"{rem.invoice_number}: {exc.message}")
                state.store.log_event(
                    "reminder.error",
                    {"invoice_id": rem.invoice_id, "stage": rem.stage, "error": exc.message},
                )
                continue
            state.store.mark_reminder(rem.id, "sent", sent=True, at=state.clock.now())
            state.store.log_event(
                "reminder.sent", {"invoice_id": rem.invoice_id, "stage": rem.stage, "via": "autopilot"}
            )
            sent += 1
        return {"ok": True, "sent": sent, "skipped_final": skipped_final, "errors": errors}

    # -------------------------------------------------------------- clients --
    @app.get("/api/clients")
    def clients():
        state.refresh_invoices()
        return {
            "clients": [c.model_dump(mode="json") for c in state.store.client_stats(state.clock.today())]
        }

    # ---------------------------------------------------------------- stats --
    @app.get("/api/stats")
    def stats():
        state.refresh_invoices()
        return state.store.stats(state.clock.today())

    @app.get("/api/brief")
    def brief(force: bool = False):
        today = state.clock.today()
        if not force:
            cached = state.store.cached_brief(today)
            if cached:
                return cached.model_dump(mode="json")
        state.refresh_invoices()
        stats_now = state.store.stats(today)
        clients_now = state.store.client_stats(today)
        b = skills.weekly_brief(state.provider, stats=stats_now, clients=clients_now)
        b.generated_at = datetime.now(timezone.utc)
        state.store.cache_brief(b, today)
        return b.model_dump(mode="json")

    # -------------------------------------------------------------- command --
    @app.post("/api/command")
    def command(req: CommandRequest):
        route = skills.route_command(state.provider, req.text)
        intent = route.get("intent", "unknown")
        payload: dict = {"intent": intent, "reply": route.get("reply", "")}
        if intent == "create_invoice":
            payload["extract"] = skills.extract_invoice(
                state.provider, req.text, today=state.clock.today()
            ).model_dump(mode="json")
        elif intent == "chase_overdue":
            payload["go_to"] = "chase"
        elif intent == "show_status":
            payload["stats"] = state.store.stats(state.clock.today())
        return payload

    # ------------------------------------------------------------- settings --
    @app.post("/api/settings")
    def update_settings(req: SettingsRequest):
        if req.tone is not None:
            if req.tone not in TONES:
                raise HTTPException(422, f"tone must be one of {TONES}")
            state.store.set_kv("tone", req.tone)
        if req.autopilot is not None:
            state.store.set_kv("autopilot", "1" if req.autopilot else "0")
        return {"tone": state.tone, "autopilot": state.autopilot}

    @app.get("/api/events")
    def events(limit: int = 30):
        return {"events": state.store.recent_events(min(limit, 200))}

    # ----------------------------------------------------------- demo tools --
    @app.post("/api/demo/simulate")
    def demo_simulate(req: SimulateRequest):
        demo_only()
        gw = state.gateway
        assert isinstance(gw, MockPayPal)
        fraction = max(0.01, min(1.0, req.fraction if req.action == "partial" else 1.0))
        inv = gw.simulate_client_payment(req.invoice_id, fraction)
        state.store.upsert_invoices([inv])
        if not inv.is_open:
            state.store.prune_pending_reminders(inv.id)
        state.store.log_event("demo.client_paid", {"id": inv.id, "fraction": fraction})
        return inv.model_dump(mode="json")

    @app.post("/api/demo/advance")
    def demo_advance(req: AdvanceRequest):
        demo_only()
        offset = state.clock.advance(req.days)
        state.store.set_kv("clock_offset_days", str(offset))
        state.store.log_event("demo.time_travel", {"days": req.days, "offset": offset})
        return {"today": state.clock.today().isoformat(), "offset_days": offset}

    @app.post("/api/demo/reset")
    def demo_reset():
        demo_only()
        gw = state.gateway
        assert isinstance(gw, MockPayPal)
        gw.reset()
        state.clock.reset()
        state.store.set_kv("clock_offset_days", "0")
        state.store.set_kv("brief_cache", "")  # a cached brief would contradict the fresh book
        state.store.replace_all_invoices([])
        state.store.set_kv("demo_seeded", "0")
        n = seed_demo_data(gw, state.clock)
        state.store.set_kv("demo_seeded", "1")
        with state.store._conn() as conn:  # clear reminder/event history
            conn.execute("DELETE FROM reminders")
            conn.execute("DELETE FROM events")
        state.store.log_event("demo.reset", {"count": n})
        state.refresh_invoices()
        return {"ok": True, "seeded": n}

    # --------------------------------------------------------------- static --
    if WEB_DIR.is_dir():
        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(WEB_DIR / "index.html")

        app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")

    return app
