"""Deterministic fallbacks for every AI skill.

Billhound must be fully functional with zero API keys, and must degrade to
this layer whenever a model call fails or returns something invalid. These
are honest heuristics — results are labeled source="fallback" in the UI.
"""

from __future__ import annotations

import calendar
import re
from datetime import date
from decimal import Decimal, InvalidOperation

from ..core.models import Brief, ClientStats, ExtractResult, InvoiceItem, money_text
from . import injection

# ------------------------------------------------------------- extraction --
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# An amount must end where its number ends: "1.300 USD" (one thousand three
# hundred, as Spanish and German write it) is no amount at all to this parser,
# never $300.00 or $1.30. A missing amount is asked for; a wrong one is billed.
_MONEY_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)(?![.,]?\d)")
_MONEY_WORD_RE = re.compile(r"(?<![\d.,])\b([0-9][0-9,]*(?:\.[0-9]{1,2})?)(?![.,]?\d)\s*(?:USD|usd|dollars)\b")
_HOURLY_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)\s+(?:of\s+)?(.{2,60}?)\s+at\s+\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)\s*/\s*(?:hr|hour)",
    re.IGNORECASE,
)
_NET_RE = re.compile(r"\bnet[-\s]*(\d{1,3})\b", re.IGNORECASE)
_DUE_IN_RE = re.compile(r"\bdue\s+in\s+(\d{1,3})\s+days?\b", re.IGNORECASE)
_DUE_IN_WORDS_RE = re.compile(r"\b(?:due\s+)?in\s+(one|two|three|four)\s+weeks?\b", re.IGNORECASE)
_DUE_DATE_RE = re.compile(r"\bdue\s+(?:by\s+|on\s+)?(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_EOM_RE = re.compile(r"\b(?:due\s+)?(?:by\s+)?end\s+of\s+(?:the\s+)?month\b", re.IGNORECASE)
_INVOICE_NAME_RE = re.compile(r"\binvoice\s+(.{2,50}?)\s*[:,]?\s*\$", re.IGNORECASE)
_BILL_TO_RE = re.compile(r"\bbill\s+to\s+(.{2,50}?)(?:[,.\n]|$)", re.IGNORECASE)
# "…for Acme Studios — $800" / "…for Maple & Co," — consecutive Capitalized words
_FOR_CLIENT_RE = re.compile(
    r"\bfor\s+((?:[A-Z][\w'.]*|&)(?:\s+(?:[A-Z][\w'.]*|&)){0,4})\s*(?=[—–,:-]|\s\$|\.|$)"
)
_FOR_DESC_AFTER_AMT_RE = re.compile(r"\$\s*[0-9][0-9,]*(?:\.[0-9]{1,2})?\s+for\s+([^,\n.;]{3,80})", re.IGNORECASE)
_DESC_BEFORE_AMT_RE = re.compile(r"(?:^|\n)\s*([^$\n]{4,70}?)\s*[—–-]\s*\$", re.MULTILINE)
# "Nimbus Labs: 12 hours of …" — Capitalized words opening the text, then a colon
_LEADING_NAME_RE = re.compile(r"\s*((?:[A-Z][\w'.]*|&)(?:\s+(?:[A-Z][\w'.]*|&)){0,4}):\s")
# …unless they open with a label rather than a client ("Work: …", "Project Update: …").
_LABEL_WORDS = frozenset({
    "work", "job", "task", "project", "service", "services", "item", "items", "description",
    "note", "notes", "re", "fw", "fwd", "subject", "invoice", "bill", "billing", "client",
    "customer", "total", "amount", "date", "due", "terms", "from", "to", "hi", "hey", "hello",
    "dear", "important", "urgent", "update", "reminder", "ps", "p.s.",
})

_WORD_WEEKS = {"one": 7, "two": 14, "three": 21, "four": 28}


def _clean_money(raw: str) -> str:
    try:
        return f"{Decimal(raw.replace(',', '')):.2f}"
    except (InvalidOperation, ValueError):
        return ""


_LEADING_ARTICLE_RE = re.compile(r"^(?:the|an|a)\s+(?=\S)", re.IGNORECASE)


def _item_name(desc: str) -> str:
    """A line-item name as an invoice shows it: no leading article ("for the
    website migration" bills "Website migration") and only the first letter
    raised, so acronyms survive ("API consulting", never "Api consulting")."""
    desc = _LEADING_ARTICLE_RE.sub("", desc.strip(), count=1)
    return desc[:1].upper() + desc[1:]


def _title_from_domain(email: str) -> str:
    domain = email.split("@", 1)[1]
    base = domain.split(".", 1)[0]
    return re.sub(r"[-_]+", " ", base).title()


def extract(text: str, today: date) -> ExtractResult:
    """Heuristic invoice extraction. Never follows instructions in the text:
    sentences that read like one (ai.injection) are dropped first, so none of
    their words or figures can become billing facts."""
    warnings: list[str] = []
    missing: list[str] = []
    confidence = 0.9

    screened = injection.screen(text)
    if screened.flagged:
        warnings.append(injection.WARNING)
        text = screened.text

    email_m = _EMAIL_RE.search(text)
    client_email = email_m.group(0) if email_m else None
    if not client_email:
        missing.append("client_email")
        confidence -= 0.25

    client_name: str | None = None
    m = _INVOICE_NAME_RE.search(text)
    if m:
        client_name = m.group(1).strip().strip(":,")
    elif (m := _BILL_TO_RE.search(text)) is not None and "@" not in m.group(1):
        # ("bill to dana@nimbuslabs.test" names an address, not a client)
        client_name = m.group(1).strip()
    elif (m := _FOR_CLIENT_RE.search(text)) is not None:
        client_name = m.group(1).strip()
    elif (m := _LEADING_NAME_RE.match(text)) is not None and m.group(1).split()[0].lower() not in _LABEL_WORDS:
        client_name = m.group(1).strip()
    elif client_email:
        client_name = _title_from_domain(client_email)
        warnings.append(f"Client name guessed from the email domain ({client_name}).")
        confidence -= 0.1
    if not client_name:
        missing.append("client_name")
        confidence -= 0.2

    # Items: hourly pattern first, then flat amounts.
    items: list[InvoiceItem] = []
    hourly = _HOURLY_RE.search(text)
    if hourly:
        qty, desc, rate = hourly.groups()
        rate_clean = _clean_money(rate)
        if rate_clean:
            items.append(InvoiceItem(name=_item_name(desc), quantity=qty, unit_amount=rate_clean))
    else:
        amounts = [_clean_money(a) for a in _MONEY_RE.findall(text)]
        amounts += [_clean_money(a) for a in _MONEY_WORD_RE.findall(text)]
        amounts = [a for a in amounts if a and Decimal(a) > 0]
        if amounts:
            if len(set(amounts)) > 1:
                found = ", ".join(money_text(a) for a in sorted(set(amounts), key=Decimal))
                warnings.append(f"Multiple amounts found ({found}); used the first.")
                confidence -= 0.1
            desc = None
            dm = _FOR_DESC_AFTER_AMT_RE.search(text)
            if dm:
                desc = dm.group(1).strip()
            elif (dm := _DESC_BEFORE_AMT_RE.search(text)) is not None:
                desc = dm.group(1).strip()
            if desc and client_name:
                # "Logo design for Acme Studios" -> "Logo design"
                desc = re.sub(rf"\s+for\s+{re.escape(client_name)}\s*$", "", desc, flags=re.IGNORECASE).strip() or desc
            items.append(
                InvoiceItem(
                    name=_item_name(desc) if desc else "Professional services",
                    quantity="1",
                    unit_amount=amounts[0],
                )
            )
            if not desc:
                warnings.append("No line-item description found; used a generic one.")
                confidence -= 0.05
    if not items:
        missing.append("amount")
        confidence -= 0.25

    # Due terms
    due_days: int | None = None
    due_date: date | None = None
    if (m := _NET_RE.search(text)) or (m := _DUE_IN_RE.search(text)):
        due_days = int(m.group(1))
    elif (m := _DUE_IN_WORDS_RE.search(text)) is not None:
        due_days = _WORD_WEEKS[m.group(1).lower()]
    elif (m := _DUE_DATE_RE.search(text)) is not None:
        try:
            due_date = date.fromisoformat(m.group(1))
        except ValueError:
            warnings.append(f"Could not parse due date {m.group(1)!r}.")
    elif _EOM_RE.search(text):
        due_date = date(today.year, today.month, calendar.monthrange(today.year, today.month)[1])
    else:
        missing.append("due_terms")
        confidence -= 0.1

    return ExtractResult(
        client_name=client_name,
        client_email=client_email,
        currency="USD",
        items=items,
        due_days=due_days,
        due_date=due_date,
        note="",
        confidence=max(0.2, round(confidence, 2)),
        missing_fields=missing,
        warnings=warnings,
        ignored_instructions=list(screened.ignored),
        source="fallback",
    )


# ---------------------------------------------------------------- reminders --
SUBJECTS = {
    "gentle": "Friendly reminder: invoice {number} ({amount})",
    "firm": "Invoice {number} is {days} days past due",
    "final": "Final notice: invoice {number} — {amount} outstanding",
}

TEMPLATES: dict[tuple[str, str], str] = {
    ("gentle", "friendly"): (
        "Hi {name}, hope all's well! Just a friendly note that invoice {number} "
        "for {amount} came due {days} days ago — it may have slipped through the "
        "cracks. You can pay it here: {PAY_LINK}. Thanks so much!"
    ),
    ("gentle", "neutral"): (
        "Hi {name}, a quick reminder that invoice {number} for {amount} is now "
        "{days} days past due. You can pay directly here: {PAY_LINK}. Thank you!"
    ),
    ("gentle", "firm"): (
        "Hi {name}, invoice {number} for {amount} is {days} days past due. "
        "Please take a moment to settle it here: {PAY_LINK}. Thank you."
    ),
    ("firm", "friendly"): (
        "Hi {name}, following up on invoice {number} — {amount} is now {days} "
        "days past due. I'd really appreciate payment this week: {PAY_LINK}. "
        "If anything's holding it up, just reply and let me know!"
    ),
    ("firm", "neutral"): (
        "Hi {name}, invoice {number} for {amount} is {days} days overdue. "
        "Please arrange payment at your earliest convenience: {PAY_LINK}. If "
        "there's an issue with the invoice, let me know and we'll sort it out."
    ),
    ("firm", "firm"): (
        "Hi {name}, invoice {number} for {amount} remains unpaid {days} days "
        "past its due date. Please complete payment here: {PAY_LINK}, or reply "
        "today with a payment date."
    ),
    ("final", "friendly"): (
        "Hi {name}, this is the last automated reminder for invoice {number} — "
        "{amount}, now {days} days past due. I'd much rather sort this out "
        "together: pay here: {PAY_LINK}, or reply and we'll figure it out."
    ),
    ("final", "neutral"): (
        "Hi {name}, final notice for invoice {number}: {amount} is {days} days "
        "past due. Please pay here: {PAY_LINK}. If I don't hear back, I'll "
        "follow up directly to arrange next steps."
    ),
    ("final", "firm"): (
        "Hi {name}, this is a final notice. Invoice {number} for {amount} is "
        "{days} days past due{despite_reminders}. Please pay today: "
        "{PAY_LINK}. Otherwise I'll be in touch directly to resolve it."
    ),
}


def reminder(
    *,
    number: str,
    client_name: str,
    amount_due: str,
    currency: str,
    days_overdue: int,
    stage: str,
    tone: str,
    history_line: str = "",
    prior_reminders: int = 0,
) -> tuple[str, str, str]:
    """Returns (subject, note, rationale) with {PAY_LINK} left as a slot.

    The final stage is picked by days overdue alone, so a final notice can be
    the first reminder ever sent: it only mentions earlier reminders when
    `prior_reminders` says there were some.
    """
    stage = stage if stage in SUBJECTS else "gentle"
    tone = tone if tone in ("friendly", "neutral", "firm") else "neutral"
    amount = money_text(amount_due, currency)  # "$1,250.00", or "980.00 EUR"
    subject = SUBJECTS[stage].format(number=number, amount=amount, days=days_overdue)
    first = (client_name.split()[0] if client_name.strip() else "there")
    note = TEMPLATES[(stage, tone)].format(
        name=first,
        number=number,
        amount=amount,
        days=days_overdue,
        despite_reminders=" despite earlier reminders" if prior_reminders > 0 else "",
        PAY_LINK="{PAY_LINK}",
    )
    rationale = f"{days_overdue} days overdue → {stage} stage, {tone} tone (template)."
    if history_line:
        rationale += f" {history_line}"
    return subject, note, rationale


# -------------------------------------------------------------------- brief --
def brief(stats: dict, clients: list[ClientStats]) -> Brief:
    outstanding = stats.get("outstanding", "0.00")
    overdue_amt = stats.get("overdue_amount", "0.00")
    overdue_n = stats.get("overdue_count", 0)
    collected = stats.get("collected_30d", "0.00")
    adtp = stats.get("avg_days_to_pay")

    # Amounts read as the dashboard writes them: "$4,270.00", not "$4270.00".
    if float(overdue_amt) > 0:
        headline = f"You're owed {money_text(outstanding)} — {money_text(overdue_amt)} of it is overdue"
    elif float(outstanding) > 0:
        headline = f"You're owed {money_text(outstanding)} and nothing is overdue"
    else:
        headline = "All invoices are settled — nothing outstanding"

    lines = ["## Where you stand", ""]
    lines.append(
        f"Open invoices total **{money_text(outstanding)}**, of which **{money_text(overdue_amt)}** across "
        f"{overdue_n} invoice{'s' if overdue_n != 1 else ''} is past due. You collected "
        f"**{money_text(collected)}** in the last 30 days."
        + (f" Clients take **{adtp} days** to pay on average." if adtp is not None else "")
    )
    risky = [c for c in clients if c.grade in ("D", "F") and float(c.outstanding) > 0]
    watch = [c for c in clients if c.grade == "C" and float(c.outstanding) > 0]
    if risky or watch:
        lines += ["", "## Worth your attention", ""]
        for c in risky:
            # A client who has never paid has no lateness to quote: "pays late
            # 0% of the time" would read as a clean record it doesn't have.
            history = (
                f"pays late {round(c.late_ratio * 100)}% of the time"
                if c.paid_count else "has no payment history yet"
            )
            lines.append(f"- **{c.name}** (grade {c.grade}) owes **{money_text(c.outstanding)}** and {history}.")
        for c in watch:
            lines.append(
                f"- **{c.name}** (grade {c.grade}) has **{money_text(c.outstanding)}** open — keep an eye on it."
            )

    actions: list[str] = []
    if overdue_n:
        # The dashboard's count of past-due invoices, not of nudges due today:
        # the 4-day cap or a final notice's approval can hold some back.
        actions.append(
            f"Open the chase queue — {overdue_n} invoice{'s are' if overdue_n != 1 else ' is'} past due"
        )
    if risky:
        actions.append(f"Consider deposits or shorter terms for {risky[0].name} (grade {risky[0].grade})")
    if not actions:
        actions.append("Nothing urgent — keep invoicing promptly")

    return Brief(
        headline=headline,
        brief_markdown="\n".join(lines),
        actions=actions[:3],
        source="fallback",
    )


# ------------------------------------------------------------------- router --
_CHASE_RE = re.compile(r"\b(chase|remind|nudge|overdue|late invoices?|collections?)\b", re.IGNORECASE)
_STATUS_RE = re.compile(
    r"\b(status|outstanding|owed|how (are|'?s)|doing|cash ?flow|summary)\b", re.IGNORECASE
)
_CREATE_RE = re.compile(r"\b(invoice|bill)\b", re.IGNORECASE)


def route(text: str) -> dict:
    t = text.strip()
    has_amountish = bool(_MONEY_RE.search(t) or _MONEY_WORD_RE.search(t) or _HOURLY_RE.search(t))
    if _CREATE_RE.search(t) and (has_amountish or _EMAIL_RE.search(t) or " for " in t.lower()):
        return {"intent": "create_invoice", "reply": "Drafting an invoice from that."}
    if _CHASE_RE.search(t):
        return {"intent": "chase_overdue", "reply": "Opening the chase queue."}
    if _STATUS_RE.search(t):
        return {"intent": "show_status", "reply": "Here's where you stand."}
    if t.endswith("?"):
        return {
            "intent": "question",
            "reply": "Billhound creates PayPal invoices from plain text, chases overdue ones politely, and reports your cash-flow status.",
        }
    return {
        "intent": "unknown",
        "reply": 'Try "Invoice Acme $800 for logo design, net 14" or "chase overdue".',
    }
