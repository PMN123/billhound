"""Structured outputs: the JSON schemas Claude's replies are held to.

Each schema is derived from the domain model its reply feeds (core.models):
the fields the model writes, every one required, so a reply can never omit
a key and keeps the documented key order. The constraints Billhound applies
afterwards (confidence 0..1, at most three brief actions, short subjects,
net terms of 0..365 days) are declared too. The API rejects such keywords,
so the SDK's transform_schema moves them into the field's description, where
the model still reads them, and sets additionalProperties false on every
object; skills.py keeps enforcing them after parsing, with every lint rule
and the deterministic fallback unchanged.

Built once, at import (app startup): every request sends byte-identical
schemas, so the API's 24-hour grammar cache keeps hitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Optional

from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, Field, create_model

from ..core.models import Brief, ExtractResult, InvoiceDraftInput, InvoiceItem, ReminderDraft


@dataclass(frozen=True)
class OutputSchema:
    """One skill's reply schema, ready for ``output_config.format``."""

    name: str                 # the skill: "extract" | "reminder" | "brief" | "screen"
    reply_model: type[BaseModel]
    format: dict[str, Any]    # {"type": "json_schema", "schema": {...}}

    @property
    def schema(self) -> dict[str, Any]:
        return self.format["schema"]


def _reply_model(name: str, source: type[BaseModel], fields: dict[str, Any]) -> type[BaseModel]:
    """A model of what the AI writes: these fields of ``source``, all required.

    ``fields`` maps a field name to None (take the source's annotation as is)
    or to (annotation, Field(...)) to narrow it for the reply.
    """
    spec: dict[str, Any] = {}
    for field, override in fields.items():
        if field not in source.model_fields:
            raise KeyError(f"{source.__name__} has no field {field!r}")
        spec[field] = override or (source.model_fields[field].annotation, ...)
    return create_model(name, __config__=ConfigDict(extra="forbid"), **spec)


def _build(name: str, reply_model: type[BaseModel]) -> OutputSchema:
    return OutputSchema(name, reply_model, {"type": "json_schema", "schema": transform_schema(reply_model)})


_LineItem = _reply_model("LineItem", InvoiceItem, {
    "name": None,
    "quantity": (str, Field(..., description='How many units, as a decimal string, e.g. "12"')),
    "unit_amount": (str, Field(..., description='Price per unit as a plain decimal string with 2 decimals, e.g. "95.00"')),
})

# The bound an invoice's net terms take (0..365 days), straight from the model.
_TermDays = Annotated[(int, *InvoiceDraftInput.model_fields["term_days"].metadata)]

_Extraction = _reply_model("InvoiceExtraction", ExtractResult, {
    "client_name": None,
    "client_email": None,
    "currency": (str, Field(..., description="3-letter currency code, USD unless the text says otherwise")),
    "items": (list[_LineItem], ...),
    "due_days": (Optional[_TermDays], Field(..., description="Net payment terms in days")),
    "due_date": None,
    "note": None,
    "confidence": (float, Field(..., ge=0, le=1)),
    "missing_fields": None,
    "warnings": None,
})

_Reminder = _reply_model("ReminderReply", ReminderDraft, {
    "subject": (str, Field(..., max_length=80)),
    "note": None,
    "rationale": None,
})

_Brief = _reply_model("BriefReply", Brief, {
    "headline": (str, Field(..., max_length=90)),
    "brief_markdown": None,
    "actions": (list[str], Field(..., max_length=3)),
})

# The injection screen's verdict (ai.screen). No domain model feeds it: the
# reply is read into core.models.ScreenVerdict, under these wire names.
_ScreenReply = create_model(
    "InjectionScreenReply",
    __config__=ConfigDict(extra="forbid"),
    suspected_injection=(bool, ...),
    reason=(str, Field(..., max_length=300, description="One short sentence saying why")),
)

EXTRACT = _build("extract", _Extraction)
REMINDER = _build("reminder", _Reminder)
BRIEF = _build("brief", _Brief)
SCREEN = _build("screen", _ScreenReply)
ALL: tuple[OutputSchema, ...] = (EXTRACT, REMINDER, BRIEF, SCREEN)
