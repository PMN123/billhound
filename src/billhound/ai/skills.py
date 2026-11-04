"""AI skill orchestration: prompt → model → validate → lint → (or) fall back.

Design rules:
- A provider failure, malformed JSON, or lint violation NEVER propagates:
  every skill returns a valid object, tagged source="ai" or source="fallback".
- One retry with a terse "JSON only" nudge, then deterministic fallback.
- Model text is sanitized: reminders must cite the real invoice number and
  amount; URLs the model invented are stripped; the brief may not contain
  dollar figures absent from its input.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Callable, Optional

from pydantic import ValidationError

from ..core.models import Brief, ClientStats, ExtractResult, Invoice, ReminderDraft
from . import fallback, prompts
from .provider import AIError, LLMProvider

_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)
_URL_RE = re.compile(r"https?://\S+|\bwww\.\S+")
_MONEY_IN_TEXT_RE = re.compile(r"\$\s?[\d,]+(?:\.\d{1,2})?")


def _parse_json(text: str) -> dict:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(cleaned[start : end + 1])


def _call_json(
    provider: LLMProvider,
    system: str,
    user: str,
    *,
    max_tokens: int = 1200,
) -> Optional[dict]:
    """One attempt + one 'JSON only' retry. None means: use the fallback."""
    attempt_user = user
    for _ in range(2):
        try:
            raw = provider.complete(system, attempt_user, max_tokens=max_tokens)
            return _parse_json(raw)
        except (AIError, ValueError, json.JSONDecodeError):
            attempt_user = user + "\n\nReturn ONLY the JSON object. No prose, no code fences."
    return None


# -------------------------------------------------------------- extraction --
def extract_invoice(provider: Optional[LLMProvider], text: str, *, today: date) -> ExtractResult:
    if provider is None:
        return fallback.extract(text, today)
    system, user = prompts.build_extract_prompt(text, today)
    data = _call_json(provider, system, user)
    if data is None:
        return fallback.extract(text, today)
    try:
        data.setdefault("currency", "USD")
        result = ExtractResult.model_validate({**data, "source": "ai"})
    except ValidationError:
        return fallback.extract(text, today)

    # Post-validation lint: emails must look like emails; confidence clamped.
    if result.client_email and not re.fullmatch(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", result.client_email
    ):
        result.warnings.append(f"Discarded invalid email {result.client_email!r}.")
        result.client_email = None
        if "client_email" not in result.missing_fields:
            result.missing_fields.append("client_email")
    result.confidence = max(0.0, min(1.0, result.confidence))
    if not result.items and "amount" not in result.missing_fields:
        result.missing_fields.append("amount")
    return result


# --------------------------------------------------------------- reminders --
def _history_line(client_stats: Optional[ClientStats]) -> str:
    if client_stats is None or client_stats.paid_count == 0:
        return "No payment history with this client yet."
    if client_stats.avg_days_late > 0:
        return (
            f"This client pays late {round(client_stats.late_ratio * 100)}% of the time, "
            f"typically ~{round(client_stats.avg_days_late)} days late (grade {client_stats.grade})."
        )
    return f"This client has paid {client_stats.paid_count} invoice(s) on time (grade {client_stats.grade})."


def _fill_slots(text: str, invoice: Invoice) -> str:
    link = invoice.pay_link or "the payment link on the invoice"
    return text.replace("{PAY_LINK}", link)


def _lint_reminder(subject: str, note: str, invoice: Invoice) -> tuple[str, str]:
    amount = invoice.due_amount
    # Strip URLs the model wrote itself; the only link allowed is the slot.
    subject = _URL_RE.sub("", subject).strip() or f"Reminder: invoice {invoice.number}"
    note = _URL_RE.sub("{PAY_LINK}", note)
    if "{PAY_LINK}" not in note:
        note += "\n\nYou can pay here: {PAY_LINK}"
    if invoice.number not in subject and invoice.number not in note:
        note += f"\n(Invoice {invoice.number})"
    if amount not in note.replace(",", "") and amount not in subject.replace(",", ""):
        note += f"\nAmount due: ${amount}"
    if len(note) > 1200:
        note = note[:1197] + "…"
    return subject[:120], note


def draft_reminder(
    provider: Optional[LLMProvider],
    *,
    invoice: Invoice,
    stage: str,
    tone: str,
    client_stats: Optional[ClientStats],
    prior_reminders: int,
    today: date,
) -> ReminderDraft:
    days = invoice.days_overdue(today)
    history = _history_line(client_stats)

    subject = note = rationale = None
    source = "fallback"
    if provider is not None:
        system, user = prompts.build_reminder_prompt(
            invoice_number=invoice.number,
            client_name=invoice.client_name,
            amount_due=invoice.due_amount,
            currency=invoice.currency,
            days_overdue=days,
            stage=stage,
            tone=tone,
            prior_reminders=prior_reminders,
            history_line=history,
        )
        data = _call_json(provider, system, user, max_tokens=700)
        if data and isinstance(data.get("subject"), str) and isinstance(data.get("note"), str):
            subject, note = data["subject"].strip(), data["note"].strip()
            rationale = str(data.get("rationale", "")).strip()
            source = "ai"

    if subject is None or note is None:
        subject, note, rationale = fallback.reminder(
            number=invoice.number,
            client_name=invoice.client_name,
            amount_due=invoice.due_amount,
            currency=invoice.currency,
            days_overdue=days,
            stage=stage,
            tone=tone,
            history_line=history,
        )
        source = "fallback"

    subject, note = _lint_reminder(subject, note, invoice)
    note = _fill_slots(note, invoice)
    return ReminderDraft(
        invoice_id=invoice.id,
        invoice_number=invoice.number,
        stage=stage,
        tone=tone,
        subject=subject,
        note=note,
        rationale=rationale or f"{days} days overdue → {stage} stage.",
        status="pending",
        source=source,
    )


# ------------------------------------------------------------------- brief --
def _novel_money_figures(markdown: str, input_blob: str) -> list[str]:
    """Dollar figures in the text that don't appear in the input data."""
    allowed = {m.replace(" ", "").replace(",", "") for m in _MONEY_IN_TEXT_RE.findall(input_blob)}
    # Input numbers are plain ("1750.00") — also allow them with a $ prefix.
    for n in re.findall(r"\d[\d,]*\.\d{2}", input_blob):
        allowed.add("$" + n.replace(",", ""))
    novel = []
    for m in _MONEY_IN_TEXT_RE.findall(markdown):
        if m.replace(" ", "").replace(",", "") not in allowed:
            novel.append(m)
    return novel


def weekly_brief(
    provider: Optional[LLMProvider], *, stats: dict, clients: list[ClientStats]
) -> Brief:
    if provider is None:
        return fallback.brief(stats, clients)
    client_dicts = [c.model_dump(mode="json") for c in clients]
    system, user = prompts.build_brief_prompt(stats, client_dicts)
    data = _call_json(provider, system, user, max_tokens=800)
    if data is None:
        return fallback.brief(stats, clients)
    try:
        result = Brief.model_validate({**data, "source": "ai"})
    except ValidationError:
        return fallback.brief(stats, clients)

    input_blob = json.dumps({"stats": stats, "clients": client_dicts})
    novel = _novel_money_figures(result.headline + "\n" + result.brief_markdown, input_blob)
    if novel:
        # The one unforgivable sin for this feature: invented numbers.
        return fallback.brief(stats, clients)
    result.actions = [a for a in result.actions if isinstance(a, str)][:3]
    return result


# ------------------------------------------------------------------ router --
def route_command(provider: Optional[LLMProvider], text: str) -> dict:
    routed = fallback.route(text)
    if routed["intent"] != "unknown" or provider is None:
        return routed
    system, user = prompts.build_route_prompt(text)
    data = _call_json(provider, system, user, max_tokens=200)
    if not data:
        return routed
    intent = data.get("intent")
    if intent not in ("create_invoice", "chase_overdue", "show_status", "question", "unknown"):
        return routed
    return {"intent": intent, "reply": str(data.get("reply", ""))[:300]}
