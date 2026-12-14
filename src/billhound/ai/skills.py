"""AI skill orchestration: prompt → model → validate → lint → (or) fall back.

Design rules:
- A provider failure, malformed JSON, or lint violation NEVER propagates:
  every skill returns a valid object, tagged source="ai" or source="fallback".
- At most one retry, then deterministic fallback: a terse "JSON only" nudge
  after unparseable output, twice the budget after a cut-off reply, the same
  request after a transient provider failure (rate limit, overload, network).
  A permanent failure (bad key, unknown model, invalid request, refusal) is
  not retried: the same request would fail the same way.
- Model text is sanitized: reminders must cite the real invoice number and
  amount and keep the pay-link slot; links they carry are stripped (any
  scheme or case, bare domains, email addresses); fees, interest, discounts
  and legal language send the draft back to the template. The brief may not
  state a figure absent from its input, in its text or in an action. An
  extracted note loses its links before it can reach a PayPal invoice.
- Client-written input is screened first (ai.injection): sentences that read
  like instructions to the software are dropped before either brain reads
  the text and quoted back in ``ignored_instructions``; a client name that
  reads like one never reaches a reminder. With a key, a second model
  (ai.screen, Claude Haiku 5.5) also reads what is left, in parallel with
  the extraction: warn-only, its verdict raises the review card's badge.
- No client-visible field of an extraction carries a link: the note loses
  every link, the client and item names lose anything that is unmistakably
  one (a URL, www., an email address, host/path).
- Extraction, reminders and the brief ask for structured outputs: the
  reply is held to a JSON schema derived from the model it feeds
  (ai.schemas). Every check above still runs on it.
- Every skill run is measured (core.models.AITelemetry): model, wall-clock
  latency, tokens, stop reason and estimated cost over all its attempts, or
  why the deterministic stand-in wrote the result.
"""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Any, Optional

from pydantic import ValidationError

from ..core.models import (
    AITelemetry, Brief, ClientStats, ExtractResult, Invoice, ReminderDraft, ScreenVerdict, money_text,
)
from . import fallback, injection, pricing, prompts, schemas
from .provider import AIError, Completion, LLMProvider, failure_words
from .schemas import OutputSchema

if TYPE_CHECKING:
    from .screen import InjectionScreen

log = logging.getLogger("billhound.ai")

_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)
_JSON_NUDGE = "\n\nReturn ONLY the JSON object. No prose, no code fences."

# Anything a mail client or PayPal page could turn into a link: a URL with any
# scheme in any case, mailto:/tel:, an email address, a www. host, host/path
# without a scheme (paypal.me/x, bit.ly/x), or a bare host on a common or
# punycode TLD.
_LINK_TLDS = (
    "com|net|org|io|co|me|ly|app|dev|ai|info|biz|xyz|link|page|site|online|shop|"
    "store|pay|money|cash|finance|bank|top|click|us|uk|ca|de|eu|ru|cn|example|test|invalid"
)
_UNMISTAKABLE_LINK = (
    r"\b[a-z][a-z0-9+.-]*://\S+"
    r"|\b(?:mailto|tel|sms|callto):\S+"
    r"|[\w.%+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|\bwww\d?\.\S+"
    r"|\b(?:[a-z0-9-]+\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]+)/\S*"
)
_LINK_RE = re.compile(
    _UNMISTAKABLE_LINK + rf"|\b(?:[a-z0-9-]+\.)+(?:{_LINK_TLDS}|xn--[a-z0-9-]+)\b",
    re.IGNORECASE,
)
# In a client or item name a bare domain can be the name itself ("Booking.com"):
# only what is unmistakably a link goes.
_NAME_LINK_RE = re.compile(_UNMISTAKABLE_LINK, re.IGNORECASE)
# What a reminder never needs and the prompt forbids: threats, penalties,
# invented charges or concessions. Word-bounded, so "courtesy", "feel free",
# "feedback" and "interested" stay allowed.
_FORBIDDEN_RE = re.compile(
    r"\b(?:legal(?:ly)?|lawyers?|attorneys?|solicitors?|courts?|lawsuits?|litigat\w*"
    r"|small[\s-]+claims|penalt(?:y|ies)|fees?|surcharges?|late[\s-]+charges?|interest"
    r"|collections?[\s-]+agenc(?:y|ies)|debt[\s-]+collect\w*|sent\s+to\s+collections"
    r"|credit\s+(?:bureaus?|reports?|reporting|scores?)|discounts?)\b",
    re.IGNORECASE,
)
_PARTIAL_SLOT_RE = re.compile(r"\{[A-Z_]*\Z")
_SUBJECT_MAX = 120
_REMINDER_NOTE_MAX = 1200
_EXTRACT_NOTE_MAX = 1000


def _parse_json(text: str) -> dict:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(cleaned[start : end + 1])


#: The wall clock a skill run is timed with (tests pin it).
_clock = time.perf_counter


@dataclass
class _Trace:
    """What one skill run's provider calls added up to: AITelemetry's raw data."""

    replies: list[Completion] = field(default_factory=list)  # every reply received, failed ones too
    attempts: int = 0
    used: Optional[Completion] = None   # the reply whose JSON the skill read
    failure: Optional[str] = None       # how the last failed attempt failed: "ai_error" | "bad_json"
    error: Optional[AIError] = None     # the last provider failure
    latency_ms: Optional[int] = None

    def telemetry(
        self, provider: Any, skill: str, *, source: str, reason: Optional[str] = None
    ) -> AITelemetry:
        """The run's record. ``reason`` says why a fallback wrote the result
        when the reply was fine but failed a check ("invalid", "lint", ...)."""
        last = self.used or (self.replies[-1] if self.replies else None)
        counted = [r for r in self.replies if r.input_tokens is not None and r.output_tokens is not None]
        costs = [r.cost_usd for r in self.replies]
        if not self.replies:
            # Every attempt failed before a reply came back: nothing was billed.
            cost: Optional[Decimal] = Decimal(0) if self.attempts else None
        else:
            cost = None if None in costs else sum(costs, Decimal(0))
        name = getattr(provider, "name", None)
        fell_back = source != "ai"
        why = (reason or self.failure) if fell_back else None
        return AITelemetry(
            skill=skill,
            source=source,
            provider=name,
            model=(last.model if last else None) or getattr(provider, "model", None) or None,
            attempts=self.attempts,
            latency_ms=self.latency_ms,
            input_tokens=sum(r.input_tokens for r in counted) if counted else None,
            output_tokens=sum(r.output_tokens for r in counted) if counted else None,
            stop_reason=last.stop_reason if last else None,
            cost_usd=pricing.as_text(cost) if cost is not None else None,
            prices_as_of=pricing.PRICES_AS_OF if cost is not None and name == "anthropic" else None,
            schema_enforced=bool(not fell_back and self.used is not None and self.used.schema_enforced),
            fallback_reason=why,
            error=failure_words(self.error) if why == "ai_error" and self.error is not None else None,
        )


def _no_ai(skill: str) -> AITelemetry:
    """A run with no AI configured: the deterministic stand-in, nothing asked."""
    return AITelemetry(skill=skill, fallback_reason="no_ai")


def _generate(
    provider: Any, system: str, user: str, *, max_tokens: int, schema: Optional[OutputSchema]
) -> Completion:
    """provider.generate(), or complete() for a provider that has only that."""
    generate = getattr(provider, "generate", None)
    if callable(generate):
        return generate(system, user, max_tokens=max_tokens, schema=schema)
    text = provider.complete(system, user, max_tokens=max_tokens)
    return Completion(text=text, model=str(getattr(provider, "model", "") or getattr(provider, "name", "")))


def _call_json(
    provider: LLMProvider,
    system: str,
    user: str,
    *,
    max_tokens: int = 2048,
    schema: Optional[OutputSchema] = None,
    trace: Optional[_Trace] = None,
) -> Optional[dict]:
    """One attempt + at most one retry. None means: use the fallback.

    ``schema`` asks for structured outputs (the provider may not take it).
    ``trace``, when given, collects every reply and failure, and the run's
    wall-clock time.
    """
    trace = trace if trace is not None else _Trace()
    started = _clock()
    attempt_user, budget = user, max_tokens
    try:
        for attempt in (1, 2):
            trace.attempts += 1
            try:
                reply = _generate(provider, system, attempt_user, max_tokens=budget, schema=schema)
            except AIError as exc:  # the provider has logged it
                trace.error, trace.failure = exc, "ai_error"
                if exc.completion is not None:
                    trace.replies.append(exc.completion)  # billed even though it failed
                if not exc.retryable:
                    return None
                if exc.truncated:
                    budget *= 2
                continue
            trace.replies.append(reply)
            try:
                data = _parse_json(reply.text)
            except ValueError:  # json.JSONDecodeError included
                trace.failure = "bad_json"
                log.warning(
                    "billhound: AI provider %s replied without a parseable JSON object (attempt %d of 2)",
                    provider.name, attempt,
                )
                attempt_user = user + _JSON_NUDGE
                continue
            trace.used = reply
            return data
        return None
    finally:
        trace.latency_ms = round((_clock() - started) * 1000)


def _without_links(text: str) -> str:
    return " ".join(_LINK_RE.sub(" ", text).split())


# -------------------------------------------------------------- extraction --
def _clean_note(note: str) -> tuple[str, bool]:
    """(note without links, whether any were removed). It is shown to the client."""
    cleaned = _LINK_RE.sub(" ", note)
    removed = cleaned != note
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if len(cleaned) > _EXTRACT_NOTE_MAX:
        cleaned = cleaned[: _EXTRACT_NOTE_MAX - 1].rstrip() + "…"
    return cleaned, removed


def _parsed(text: str, today: date, telemetry: AITelemetry) -> ExtractResult:
    result = fallback.extract(text, today)
    result.telemetry = telemetry
    return result


#: Runs second-model screens alongside the extraction they vet.
_SCREEN_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="billhound-screen")
#: The longest an extraction waits on its screen (each call is capped by the
#: screen's own client timeout well before this).
_SCREEN_WAIT_S = 60.0


def _screen_later(screen: Optional["InjectionScreen"], text: str) -> Optional[Future]:
    if screen is None or not text.strip():
        return None
    return _SCREEN_POOL.submit(screen.check, text)


def _screen_verdict(screen: Optional["InjectionScreen"], pending: Optional[Future]) -> Optional[ScreenVerdict]:
    if screen is None or pending is None:
        return None
    try:
        return pending.result(timeout=_SCREEN_WAIT_S)
    except FutureTimeout:
        log.warning("billhound: injection screen (%s) took longer than %ss", screen.model, _SCREEN_WAIT_S)
        return ScreenVerdict(model=screen.model, error="timed out")
    except Exception as exc:  # noqa: BLE001 - warn-only: a broken screen never costs the draft
        log.warning("billhound: injection screen (%s) crashed: %s", screen.model, type(exc).__name__)
        return ScreenVerdict(model=screen.model, error="unexpected reply")


def _scrub_names(result: ExtractResult) -> None:
    """The client name and item names go onto the PayPal invoice the client
    sees: a link one of them carries (copied from client text, by either
    brain) must not ride along."""
    removed = False
    if result.client_name and _NAME_LINK_RE.search(result.client_name):
        result.client_name = " ".join(_NAME_LINK_RE.sub(" ", result.client_name).split()) or None
        removed = True
        if result.client_name is None and "client_name" not in result.missing_fields:
            result.missing_fields.append("client_name")
    for item in result.items:
        if _NAME_LINK_RE.search(item.name):
            item.name = " ".join(_NAME_LINK_RE.sub(" ", item.name).split()) or "Professional services"
            removed = True
    if removed:
        result.warnings.append(
            "Removed a link from the client or item name; the PayPal invoice carries its own pay button."
        )


def extract_invoice(
    provider: Optional[LLMProvider],
    text: str,
    *,
    today: date,
    screen: Optional["InjectionScreen"] = None,
) -> ExtractResult:
    """An invoice draft from client text, by the AI or the parser.

    ``screen`` (ai.screen), when given, reads the same screened text in
    parallel and its verdict rides along as ``result.screen``: warn-only, it
    changes nothing else.
    """
    screened = injection.screen(text)
    pending = _screen_later(screen, screened.text)
    result = _extract(provider, text, screened, today)
    _scrub_names(result)
    result.screen = _screen_verdict(screen, pending)
    return result


def _extract(
    provider: Optional[LLMProvider], text: str, screened: injection.Screened, today: date
) -> ExtractResult:
    # The parser screens the text itself (same detector, same result).
    if provider is None:
        return _parsed(text, today, _no_ai("extract"))
    if not screened.text.strip():  # nothing but instructions: nothing to bill
        return _parsed(text, today, _Trace().telemetry(provider, "extract", source="fallback", reason="screened"))
    # The model never sees an instruction-like sentence: it cannot follow one.
    system, user = prompts.build_extract_prompt(screened.text, today)
    trace = _Trace()
    data = _call_json(provider, system, user, schema=schemas.EXTRACT, trace=trace)
    if data is None:
        return _parsed(text, today, trace.telemetry(provider, "extract", source="fallback"))
    try:
        data.setdefault("currency", "USD")
        if data.get("note") is None:
            data["note"] = ""
        result = ExtractResult.model_validate({**data, "source": "ai"})
    except ValidationError:
        return _parsed(text, today, trace.telemetry(provider, "extract", source="fallback", reason="invalid"))
    result.telemetry = trace.telemetry(provider, "extract", source="ai")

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
    # The note is written onto the PayPal invoice the client sees: a link the
    # model copied out of client text must not ride along.
    result.note, removed = _clean_note(result.note)
    if removed:
        result.warnings.append(
            "Removed a link from the suggested note; the PayPal invoice carries its own pay button."
        )
    result.ignored_instructions = list(screened.ignored)
    if screened.flagged and injection.WARNING not in result.warnings:
        result.warnings.insert(0, injection.WARNING)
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


def _forbidden_terms(text: str, client_name: str) -> list[str]:
    """Forbidden words in the text, ignoring the client's own name ("Court St.
    Media"), and its first word as a greeting uses it ("Hi Court,"): that one
    only capitalized as in the name, so a lowercase "court" still counts."""
    name = client_name.strip()
    if name:
        text = re.sub(re.escape(name), " ", text, flags=re.IGNORECASE)
        text = re.sub(rf"\b{re.escape(name.split()[0])}\b", " ", text)
    return [m.group(0) for m in _FORBIDDEN_RE.finditer(text)]


def _lint_reminder(subject: str, note: str, invoice: Invoice) -> tuple[str, str]:
    number, amount = invoice.number, invoice.due_amount
    # Strip links the model (or client-supplied text) wrote; the only link
    # allowed is the slot.
    subject = _without_links(subject)[:_SUBJECT_MAX].strip() or f"Reminder: invoice {number}"
    note = _LINK_RE.sub("{PAY_LINK}", note)

    def tail_for(body: str) -> str:
        lines = []
        if "{PAY_LINK}" not in body:
            lines.append("\n\nYou can pay here: {PAY_LINK}")
        if number not in subject and number not in body:
            lines.append(f"\n(Invoice {number})")
        # Grouping commas don't hide an amount: "$1,750.00" quotes "1750.00".
        if amount not in body.replace(",", "") and amount not in subject.replace(",", ""):
            lines.append(f"\nAmount due: {money_text(amount, invoice.currency)}")
        return "".join(lines)

    tail = tail_for(note)
    if len(note) + len(tail) > _REMINDER_NOTE_MAX:
        # Cut the model's text, never the lines that make the reminder work:
        # keep room for all of them, then re-check what the cut removed.
        room = _REMINDER_NOTE_MAX - len(tail_for("")) - 1
        note = _PARTIAL_SLOT_RE.sub("", note[:room]).rstrip() + "…"
        tail = tail_for(note)
    return subject, note + tail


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
    # The name can come from client-written text; it greets, it never links,
    # and one that reads like an instruction greets nobody ("Hi there").
    client_name = _without_links(invoice.client_name)
    if injection.screen(client_name).flagged:
        client_name = ""

    subject = note = rationale = None
    source = "fallback"
    trace, reason = _Trace(), None
    if provider is not None:
        system, user = prompts.build_reminder_prompt(
            invoice_number=invoice.number,
            client_name=client_name,
            amount_due=invoice.due_amount,
            currency=invoice.currency,
            days_overdue=days,
            stage=stage,
            tone=tone,
            prior_reminders=prior_reminders,
            history_line=history,
        )
        data = _call_json(provider, system, user, max_tokens=2048, schema=schemas.REMINDER, trace=trace)
        if (
            data
            and isinstance(data.get("subject"), str)
            and isinstance(data.get("note"), str)
            and data["note"].strip()
        ):
            subject, note = data["subject"].strip(), data["note"].strip()
            banned = _forbidden_terms(f"{subject}\n{note}", client_name)
            if banned:
                log.info(
                    "billhound: AI reminder for invoice %s used %s; using the template",
                    invoice.number, sorted({b.lower() for b in banned}),
                )
                subject = note = None
                reason = "lint"
            else:
                rationale = str(data.get("rationale", "")).strip()
                source = "ai"
        elif data is not None:
            reason = "invalid"

    if subject is None or note is None:
        subject, note, rationale = fallback.reminder(
            number=invoice.number,
            client_name=client_name,
            amount_due=invoice.due_amount,
            currency=invoice.currency,
            days_overdue=days,
            stage=stage,
            tone=tone,
            history_line=history,
            prior_reminders=prior_reminders,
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
        telemetry=(
            _no_ai("reminder") if provider is None
            else trace.telemetry(provider, "reminder", source=source, reason=reason)
        ),
    )


# ------------------------------------------------------------------- brief --
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_MONEY_VALUE_RE = re.compile(r"\d+\.\d{2}")
# A figure as a writer would put it: "$1,750", "$ 1750.00", "USD 4,200",
# "1,750 USD", "99999 dollars", "73%", "40 percent", "42". Not digits inside
# words or versions ("Q4", "v1.2").
_FIGURE_RE = re.compile(
    r"(?<![\w.,])"
    r"(?P<pre>\$\s?|\bUS\$\s?|\bUSD\s?)?"
    r"(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?P<post>\s?(?:%|percent\b|per\s?cent\b)|\s?(?:USD|dollars?)\b)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _InputFigures:
    numbers: frozenset   # every number in the input: values, keys ("collected_30d", "22-45"), dates
    money: frozenset     # money values ("1750.00")
    percents: frozenset  # *_ratio values as percentages (0.333 -> 33.3, 33)


def _input_figures(data: Any) -> _InputFigures:
    numbers: set = set()
    money: set = set()
    percents: set = set()

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                numbers.update(Decimal(n) for n in _NUMBER_RE.findall(str(k)))
                walk(v, str(k))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key)
        elif isinstance(value, bool) or value is None:
            return
        elif isinstance(value, (int, float)):
            d = Decimal(str(value))
            numbers.add(d)
            if key.endswith("_ratio"):
                pct = d * 100  # the fallback and history lines state these as percentages
                percents.update(
                    {pct, pct.quantize(Decimal(1), ROUND_HALF_UP), pct.quantize(Decimal(1), ROUND_HALF_EVEN)}
                )
        elif isinstance(value, str):
            numbers.update(Decimal(n) for n in _NUMBER_RE.findall(value))
            if _MONEY_VALUE_RE.fullmatch(value):
                money.add(Decimal(value))

    walk(data)
    return _InputFigures(frozenset(numbers), frozenset(money), frozenset(percents))


def _novel_figures(text: str, allowed: _InputFigures) -> list[str]:
    """Figures in the text that its input data doesn't contain.

    Values compare as decimals, so "$1,750" matches "1750.00". An amount must
    match a money value, a percentage a ratio (or an input number), and any
    other number some number in the input.
    """
    novel = []
    for m in _FIGURE_RE.finditer(text):
        value = Decimal(m.group("num").replace(",", ""))
        pre = (m.group("pre") or "").strip()
        post = (m.group("post") or "").strip().lower()
        if pre or post in ("usd", "dollar", "dollars"):
            ok = value in allowed.money
        elif post:
            ok = value in allowed.percents or value in allowed.numbers
        else:
            ok = value in allowed.numbers
        if not ok:
            novel.append(m.group(0).strip())
    return novel


def _templated_brief(stats: dict, clients: list[ClientStats], telemetry: AITelemetry) -> Brief:
    result = fallback.brief(stats, clients)
    result.telemetry = telemetry
    return result


def weekly_brief(
    provider: Optional[LLMProvider], *, stats: dict, clients: list[ClientStats]
) -> Brief:
    if provider is None:
        return _templated_brief(stats, clients, _no_ai("brief"))
    # The grade's working (breakdown) is for the Clients page, not the brief.
    client_dicts = [c.model_dump(mode="json", exclude={"breakdown"}) for c in clients]
    system, user = prompts.build_brief_prompt(stats, client_dicts)
    trace = _Trace()
    data = _call_json(provider, system, user, max_tokens=2048, schema=schemas.BRIEF, trace=trace)
    if data is None:
        return _templated_brief(stats, clients, trace.telemetry(provider, "brief", source="fallback"))
    try:
        result = Brief.model_validate({**data, "source": "ai"})
    except ValidationError:
        return _templated_brief(
            stats, clients, trace.telemetry(provider, "brief", source="fallback", reason="invalid")
        )

    allowed = _input_figures({"stats": stats, "clients": client_dicts})
    novel = _novel_figures(result.headline + "\n" + result.brief_markdown, allowed)
    if novel:
        # The one unforgivable sin for this feature: invented numbers.
        log.info("billhound: AI brief stated figures absent from its input %s; using the template", novel)
        return _templated_brief(
            stats, clients, trace.telemetry(provider, "brief", source="fallback", reason="figures")
        )
    # Actions obey the same rule; an action with an invented figure is dropped.
    result.actions = [a for a in result.actions if isinstance(a, str) and not _novel_figures(a, allowed)][:3]
    result.telemetry = trace.telemetry(provider, "brief", source="ai")
    return result


# ------------------------------------------------------------------ router --
def route_command(provider: Optional[LLMProvider], text: str) -> dict:
    """The command bar's intent. The keyword router answers first; the AI is
    asked only when it can't tell, and then the result carries "telemetry"
    (that run's AITelemetry, as JSON)."""
    routed = fallback.route(text)
    if routed["intent"] != "unknown" or provider is None:
        return routed
    system, user = prompts.build_route_prompt(injection.screen(text).text)
    trace = _Trace()
    data = _call_json(provider, system, user, max_tokens=1024, trace=trace)
    intent = data.get("intent") if data else None
    if intent not in ("create_invoice", "chase_overdue", "show_status", "question", "unknown"):
        reason = "invalid" if data else None
        telemetry = trace.telemetry(provider, "route", source="fallback", reason=reason)
        return {**routed, "telemetry": telemetry.model_dump(mode="json")}
    telemetry = trace.telemetry(provider, "route", source="ai")
    return {"intent": intent, "reply": str(data.get("reply", ""))[:300], "telemetry": telemetry.model_dump(mode="json")}
