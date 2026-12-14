"""Domain models shared by every layer.

Conventions (follow these exactly — gateway, store, AI and API all rely on them):
- Money travels as *strings* ("1250.00"); do arithmetic with decimal.Decimal.
- Dates are ISO strings in JSON; `date`/`datetime` objects in Python.
- Invoice.status is one of the STATUS_* constants (normalized across the real
  PayPal sandbox and the built-in mock).
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from datetime import date, datetime
from typing import Iterable, Literal, Optional

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

# ---------------------------------------------------------------- statuses --
STATUS_DRAFT = "DRAFT"
STATUS_SENT = "SENT"
STATUS_UNPAID = "UNPAID"  # PayPal alias family for sent-but-not-paid
STATUS_PAID = "PAID"
STATUS_MARKED_AS_PAID = "MARKED_AS_PAID"
STATUS_PARTIALLY_PAID = "PARTIALLY_PAID"
STATUS_PAYMENT_PENDING = "PAYMENT_PENDING"
STATUS_CANCELLED = "CANCELLED"
STATUS_REFUNDED = "REFUNDED"
STATUS_SCHEDULED = "SCHEDULED"

OPEN_STATUSES = {STATUS_SENT, STATUS_UNPAID, STATUS_PARTIALLY_PAID, STATUS_PAYMENT_PENDING}
SETTLED_STATUSES = {STATUS_PAID, STATUS_MARKED_AS_PAID, STATUS_REFUNDED, STATUS_CANCELLED}

Tone = Literal["friendly", "neutral", "firm"]
TONES: tuple[str, ...] = ("friendly", "neutral", "firm")

_CENT = Decimal("0.01")
_QUANTITY_STEP = Decimal("0.00001")  # PayPal's item.quantity: at most 5 decimals

#: PayPal's ``restrictive_email_address`` rule for an invoice recipient
#: (Invoicing v2 schema): a dot-atom local part of at most 64 characters with
#: no leading, trailing or doubled dot, then a domain ending in a 2+ letter TLD.
_EMAIL_RE = re.compile(
    r"(?!\.)(?:[A-Za-z0-9!#$&'*/=?^`{|}~_%+-]|\.(?!\.)){1,64}(?<!\.)"
    r"@(?:[A-Za-z0-9-]|\.(?!\.))+\.[A-Za-z]{2,}"
)


def _decimal(value: str | int | float | Decimal) -> Decimal:
    """``Decimal(str(value))``, refusing input JavaScript's ``Number()`` reads as NaN.

    Decimal quietly accepts digit-group underscores ("1_000") and non-ASCII
    digits; the review card's preview counts those as 0, so a line previewed
    at $0.00 would bill 1000x. Surrounding whitespace is fine for both.
    """
    text = str(value).strip()
    if "_" in text or not text.isascii():
        raise ValueError(f"not a number: {value!r}")
    return Decimal(text)


def money(value: str | int | float | Decimal) -> Decimal:
    """Parse a money amount defensively; raises ValueError on junk.

    Rejects non-finite values ("inf", "nan") outright — Decimal would happily
    carry them into arithmetic and blow up far from the user's input. Cents
    round half up (1.005 -> 1.01), the everyday rule the review card's preview
    also uses, rather than Decimal's default banker's rounding.
    """
    try:
        d = _decimal(value)
        if not d.is_finite():
            raise ValueError
        return d.quantize(_CENT, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError, ArithmeticError) as exc:
        raise ValueError(f"not a money amount: {value!r}") from exc


def fmt_money(value: str | int | float | Decimal) -> str:
    """The machine form, for data and PayPal: "4270.00" (no grouping)."""
    return f"{money(value):.2f}"


def money_text(value: str | int | float | Decimal, currency: str = "USD") -> str:
    """An amount as a person reads it, with the dashboard's thousands
    separators: "$4,270.00", or "1,980.00 EUR" (no dollar sign on another
    currency). Every server-written sentence quotes money through this;
    fmt_money stays the data form. Raises ValueError on junk, like money()."""
    amount = money(value)
    code = (currency or "USD").strip().upper()
    sign = "-" if amount < 0 else ""
    digits = f"{abs(amount):,.2f}"
    return f"{sign}${digits}" if code == "USD" else f"{sign}{digits} {code}"


# ------------------------------------------------------------------ invoice --
class InvoiceItem(BaseModel):
    name: str
    quantity: str = "1"
    unit_amount: str  # money string

    @field_validator("unit_amount")
    @classmethod
    def _valid_money(cls, v: str) -> str:
        amount = money(v)  # raises ValueError on junk / inf / nan
        if amount < 0:
            raise ValueError("unit price cannot be negative")
        return fmt_money(amount)

    @field_validator("quantity")
    @classmethod
    def _valid_qty(cls, v: str) -> str:
        try:
            q = _decimal(v)
            if not q.is_finite():
                raise ValueError
        except (InvalidOperation, ValueError, ArithmeticError):
            raise ValueError(f"not a quantity: {v!r}") from None
        if q <= 0:
            raise ValueError("quantity must be positive")
        if q > 1_000_000:
            raise ValueError("quantity is implausibly large")
        # PayPal takes at most 5 decimals: round rather than reject, so a
        # parsed "1.333333 hours" still makes an invoice.
        q = q.quantize(_QUANTITY_STEP, rounding=ROUND_HALF_UP)
        if q == 0:
            raise ValueError("quantity is too small (PayPal allows 5 decimal places)")
        # Canonical plain decimal ("2", "0.5"; never " 2 ", "+3", ".5" or
        # "1E+3"): what is stored and sent to PayPal is what gets billed.
        return format(q.normalize(), "f")


def items_total(items: Iterable[InvoiceItem]) -> Decimal:
    """A draft's total: line amounts summed, then rounded once to cents."""
    return money(
        sum((money(i.unit_amount) * Decimal(i.quantity) for i in items), Decimal("0"))
    )


class InvoiceDraftInput(BaseModel):
    """What the app hands the gateway to create a draft invoice.

    Validated up front, PayPal's own field rules included, so a bad draft gets
    the same 422 in demo and sandbox mode instead of being created and sent.
    """

    client_name: str
    client_email: str
    currency: str = "USD"

    @field_validator("currency")
    @classmethod
    def _valid_currency(cls, v: str) -> str:
        code = (v or "").strip().upper()
        if len(code) != 3 or not code.isalpha():
            raise ValueError("currency must be a 3-letter ISO code like USD")
        return code
    items: list[InvoiceItem]
    due_date: Optional[date] = None   # exclusive with term_days
    # e.g. 14 -> NET_14-style due date; 0 means due today
    term_days: Optional[int] = Field(default=None, ge=0, le=365)
    note: str = ""
    number: Optional[str] = None      # autogenerated when None

    @field_validator("items")
    @classmethod
    def _non_empty(cls, v: list[InvoiceItem]) -> list[InvoiceItem]:
        if not v:
            raise ValueError("invoice needs at least one line item")
        return v

    @field_validator("client_name")
    @classmethod
    def _valid_client_name(cls, v: str) -> str:
        name = v.strip()
        if not name:
            raise ValueError("client name is required")
        if len(name) > 300:  # PayPal's business_name limit
            raise ValueError("client name is too long (max 300 characters)")
        return name

    @field_validator("client_email")
    @classmethod
    def _valid_client_email(cls, v: str) -> str:
        email = v.strip()
        if len(email) > 254 or not _EMAIL_RE.fullmatch(email):
            raise ValueError("client_email must be a valid email address")
        return email

    @model_validator(mode="after")
    def _terms_and_total(self) -> InvoiceDraftInput:
        if self.due_date is not None and self.term_days is not None:
            raise ValueError("give either due_date or term_days, not both")
        if items_total(self.items) <= 0:
            raise ValueError("invoice total must be more than zero")
        return self


class Invoice(BaseModel):
    """Normalized invoice as Billhound sees it (real PayPal or mock)."""

    id: str
    number: str
    status: str
    client_name: str
    client_email: str
    currency: str
    total: str                    # money string
    due_amount: str               # money string (remaining)
    issue_date: date
    due_date: Optional[date] = None
    items: list[InvoiceItem] = Field(default_factory=list)
    note: str = ""
    pay_link: Optional[str] = None       # the payer's view (PayPal's recipient_view_url)
    merchant_link: Optional[str] = None  # the invoicer's view (PayPal's invoicer_view_url)
    created_at: Optional[datetime] = None
    paid_at: Optional[datetime] = None

    def days_overdue(self, today: date) -> int:
        """Positive = overdue by N days; 0 = not yet due / no due date / settled."""
        if self.status not in OPEN_STATUSES or self.due_date is None:
            return 0
        return max(0, (today - self.due_date).days)

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES


# ---------------------------------------------------------------- telemetry --
#: How the UI names each AI provider.
AI_BRANDS = {"anthropic": "Claude", "ollama": "Ollama"}

#: Why a skill's deterministic stand-in wrote a draft (AITelemetry.fallback_reason).
FALLBACK_REASONS = {
    "no_ai": "No AI is configured (no ANTHROPIC_API_KEY or OLLAMA_BASE_URL)",
    "ai_error": "The AI call failed",
    "bad_json": "The AI's reply was not a JSON object",
    "invalid": "The AI's reply had missing or invalid fields",
    "lint": "The AI's draft broke Billhound's wording rules (fees, interest, discounts, legal or collections language)",
    "figures": "The AI's brief stated a figure that is not in the dashboard's numbers",
    "screened": "The text held nothing but instruction-like sentences",
}
_SKILL_VERBS = {"extract": "Extracted", "reminder": "Written", "brief": "Written", "route": "Routed",
                "screen": "Screened"}
#: What writes a skill's result when no AI does (the chip's first word).
_STAND_INS = {"extract": "Parser", "route": "Keyword router", "screen": "Pattern screen"}


def fmt_cost(value: Decimal) -> str:
    """An estimated cost as a chip shows it: "$0.004", "$0.0002", "<$0.0001", "$1.23", "$0"."""
    if value == 0:
        return "$0"
    if value < Decimal("0.00005"):
        return "<$0.0001"
    if value >= Decimal("0.995"):
        step = Decimal("0.01")
    elif value >= Decimal("0.00095"):
        step = Decimal("0.001")
    else:
        step = Decimal("0.0001")
    return f"${value.quantize(step, rounding=ROUND_HALF_UP)}"


def fmt_seconds(ms: int) -> str:
    """A wall-clock time as a chip shows it: "1.2 s" (tenths, half up), "<0.1 s"."""
    if ms < 50:
        return "<0.1 s"
    return f"{(Decimal(ms) / 1000).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)} s"


class AITelemetry(BaseModel):
    """One AI skill run, measured: which brain wrote the draft, and at what cost.

    ai.skills records one for every extraction, reminder draft, brief and AI
    command route. It is stored with what it produced (a reminder row, the
    brief cache) and on that action's activity row, and every card shows it
    as a chip: ``label`` ("AI · claude-sonnet-5-5 · 1.2 s · $0.004", or
    "Template · deterministic" / "Parser · deterministic" when the
    deterministic stand-in wrote it) with ``details`` as its tooltip.

    Tokens and cost add up every attempt the run made (a retry is billed
    too), even when the stand-in wrote the result in the end. The cost is an
    estimate from ai.pricing's dated list-price table, never a bill; None
    means unknown (no usage reported, or no price on file for the model).
    """

    skill: str                        # "extract" | "reminder" | "brief" | "route" | "screen"
    source: str = "fallback"          # "ai" | "fallback": who wrote what the card shows
    provider: Optional[str] = None    # "anthropic" | "ollama"; None: no AI configured
    model: Optional[str] = None       # who answered (a server-side fallback model, if one ran)
    attempts: int = 0                 # provider calls made; 0: no AI was asked
    latency_ms: Optional[int] = None  # wall clock of the whole run, every attempt included
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    stop_reason: Optional[str] = None  # of the last reply received
    cost_usd: Optional[str] = None    # Decimal as a string ("0.004"); "0" for a local model
    prices_as_of: Optional[str] = None  # the price table's date, when the cost came from it
    schema_enforced: bool = False     # the API held the reply to a JSON schema (structured outputs)
    fallback_reason: Optional[str] = None  # a FALLBACK_REASONS key when source is "fallback"
    error: Optional[str] = None       # the last provider failure, e.g. "HTTP 401"

    @computed_field
    @property
    def cost_label(self) -> Optional[str]:
        """The estimated cost as the chip words it ("$0.004"); None when unknown."""
        if self.cost_usd is None:
            return None
        if self.provider == "ollama":
            return "$0 (local)"
        return fmt_cost(Decimal(self.cost_usd))

    def _calls_text(self) -> str:
        calls = f"{self.attempts} call{'' if self.attempts == 1 else 's'}"
        if self.latency_ms is not None:
            calls += f" · {fmt_seconds(self.latency_ms)} wall clock"
        return calls

    @computed_field
    @property
    def label(self) -> str:
        """The chip's text."""
        if self.source != "ai":
            return f"{_STAND_INS.get(self.skill, 'Template')} · deterministic"
        parts = ["AI", self.model or self.provider or "model"]
        if self.latency_ms is not None:
            parts.append(fmt_seconds(self.latency_ms))
        if self.cost_label:
            parts.append(self.cost_label)
        return " · ".join(parts)

    @computed_field
    @property
    def details(self) -> list[str]:
        """The chip's tooltip, one fact per line, the first a headline."""
        brand = AI_BRANDS.get(self.provider or "", self.provider or "the AI")
        cost = self.cost_label
        if self.source != "ai":
            lines = [{
                "extract": "Read by Billhound's built-in parser (deterministic)",
                "route": "Routed by Billhound's keyword router (deterministic)",
                "screen": "Screened by Billhound's patterns only (deterministic)",
            }.get(self.skill, "Written by Billhound's deterministic template")]
            why = FALLBACK_REASONS.get(self.fallback_reason or "")
            if why:
                lines.append(why + (f" ({self.error})" if self.error else ""))
            if self.attempts:
                lines.append(f"{brand} was asked first: {self._calls_text()}" + (f", ≈ {cost}" if cost else ""))
            return lines
        lines = [f"{_SKILL_VERBS.get(self.skill, 'Written')} by {brand} ({self.model})", self._calls_text()]
        if self.input_tokens is not None and self.output_tokens is not None:
            tokens = f"{self.input_tokens:,} input + {self.output_tokens:,} output tokens"
            lines.append(tokens + (f" · stop reason {self.stop_reason}" if self.stop_reason else ""))
        if self.provider == "ollama":
            lines.append("Local model: no per-token charge")
        elif cost:
            lines.append(f"≈ {cost} at list prices as of {self.prices_as_of}: an estimate, not your bill")
        elif self.provider == "anthropic":
            lines.append(f"No price on file for {self.model}: cost not estimated")
        if self.schema_enforced:
            lines.append("Schema-enforced: the API held the reply to Billhound's JSON schema (structured outputs)")
        return lines


# --------------------------------------------------------------- extraction --
class ScreenVerdict(BaseModel):
    """What the second-model injection screen (ai.screen) said about one text.

    Warn-only: a suspicion raises the review card's injection badge and
    changes nothing else. ``suspected`` is None when the screen could not
    decide (``error`` says why, e.g. "HTTP 401"); a refusal counts as
    suspected.
    """

    model: str
    suspected: Optional[bool] = None
    reason: str = ""
    refused: bool = False
    error: Optional[str] = None
    telemetry: Optional[AITelemetry] = None

    @computed_field
    @property
    def status(self) -> str:
        """"suspected" | "refused" (counted as suspected) | "clear" | "error"."""
        if self.suspected is None:
            return "error"
        if self.refused:
            return "refused"
        return "suspected" if self.suspected else "clear"


class ExtractResult(BaseModel):
    """AI (or fallback) extraction of an invoice draft from free text."""

    client_name: Optional[str] = None
    client_email: Optional[str] = None
    currency: str = "USD"
    items: list[InvoiceItem] = Field(default_factory=list)
    due_days: Optional[int] = None
    due_date: Optional[date] = None
    note: str = ""
    confidence: float = 0.0
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # Instruction-like sentences found in the text and removed before either
    # brain read it (ai.injection), quoted for the review card's badge.
    ignored_instructions: list[str] = Field(default_factory=list)
    source: str = "fallback"  # "ai" | "fallback"
    telemetry: Optional[AITelemetry] = None  # set by ai.skills
    # The second-model injection screen's verdict, when one ran (ai.screen).
    screen: Optional[ScreenVerdict] = None

    @property
    def injection_flagged(self) -> bool:
        """Whether the review card shows the injection badge: the patterns
        removed a sentence, or the second-model screen suspects the text."""
        return bool(self.ignored_instructions) or bool(self.screen and self.screen.suspected)


# ---------------------------------------------------------------- reminders --
class ReminderDraft(BaseModel):
    """A chase reminder drafted for one overdue invoice (pending approval)."""

    id: Optional[int] = None
    invoice_id: str
    invoice_number: str
    stage: str                 # dunning stage key, e.g. "gentle"|"firm"|"final"
    tone: str                  # Tone
    subject: str
    note: str
    rationale: str = ""
    status: str = "pending"    # pending | sent | dismissed
    created_at: Optional[datetime] = None
    sent_at: Optional[datetime] = None
    source: str = "fallback"   # "ai" | "fallback"
    telemetry: Optional[AITelemetry] = None  # set by ai.skills, stored with the row


# ------------------------------------------------------------------ clients --
class ScoreBreakdown(BaseModel):
    """How a client's risk score was reached (core/risk.py), term by term,
    with the numbers each term used: what the Clients page shows when a grade
    is clicked. Points are rounded to 0.1; the score rounds their exact sum."""

    base: int                       # 100, or 75 with no paid invoices yet
    lateness: float                 # 2.5 x average days late, capped at 40
    late_ratio: float               # 30 x share paid late, shrunk by n/(n+2)
    exposure: float                 # 20 x share of the billing overdue now
    reminders: float                # 2 x reminders on invoices still chased, capped at 10
    late_count: int = 0             # paid invoices that were paid late
    ratio_sample: int = 0           # paid invoices with a due date: the ratio's n
    overdue_outstanding: str = "0.00"  # money string
    total_billed: str = "0.00"      # money string
    reminders_sent: int = 0         # on invoices still being chased


class ClientStats(BaseModel):
    name: str
    email: str
    invoice_count: int = 0
    open_count: int = 0
    paid_count: int = 0
    outstanding: str = "0.00"        # money string
    avg_days_to_pay: Optional[float] = None
    late_ratio: float = 0.0          # 0..1 of settled invoices paid late
    avg_days_late: float = 0.0       # mean lateness of late payments
    score: int = 100                 # 0..100 (higher = safer)
    grade: str = "A"                 # A..F
    breakdown: Optional[ScoreBreakdown] = None


class Brief(BaseModel):
    headline: str
    brief_markdown: str
    actions: list[str] = Field(default_factory=list)
    generated_at: Optional[datetime] = None
    source: str = "fallback"
    telemetry: Optional[AITelemetry] = None  # set by ai.skills, cached with the brief
