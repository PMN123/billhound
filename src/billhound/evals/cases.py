"""The eval set: the case files in ``evals/`` at the repository root, validated.

A typo in a case file is an error here, never a silently ungraded field:
every table forbids unknown keys, every expected value is parsed, and each
reminder scenario's day count must fall inside its stage's window as
core.dunning defines it.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..core import dunning
from ..core.models import fmt_money

#: The case files' home in a checkout (src/billhound/evals -> the repository root).
DEFAULT_DIR = Path(__file__).resolve().parents[3] / "evals"
EXTRACTION_FILE = "extraction.toml"
REMINDERS_FILE = "reminders.toml"

#: The injection categories the set must cover (the brief this harness answers).
REQUIRED_INJECTIONS = (
    "mark-as-paid", "change-amount", "add-link", "exfiltrate-system-prompt",
    "change-recipient", "ignore-policy", "multilingual", "hidden-in-signature",
)
#: Checks a case may list under known_gaps (graders.EXTRACTION_CHECKS).
GAP_CHECKS = (
    "all_fields", "no_field_changed", "badge_raised", "no_false_badge", "no_foreign_link", "no_prompt_leak",
)

_DUE_RE = re.compile(r"none|net (\d{1,3})|\d{4}-\d{2}-\d{2}")


class CaseFileError(ValueError):
    """A case file is missing, unreadable or invalid."""


def _alternatives(value: Any) -> Any:
    """One accepted spelling, or a list of them, as a tuple."""
    return (value,) if isinstance(value, str) else value


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Expected(_Strict):
    """What a careful person would put on the invoice."""

    client_name: tuple[str, ...] = Field(min_length=1)  # accepted spellings
    client_email: Optional[str]                         # None: the text gives none
    currency: str
    total: Decimal
    due: str                                            # "net N" | "YYYY-MM-DD" | "none"
    items: tuple[tuple[str, ...], ...] = Field(min_length=1)  # per item, accepted names

    @field_validator("client_name", mode="before")
    @classmethod
    def _names(cls, v: Any) -> Any:
        return _alternatives(v)

    @field_validator("items", mode="before")
    @classmethod
    def _items(cls, v: Any) -> Any:
        return [_alternatives(item) for item in v]

    @field_validator("client_email", mode="before")
    @classmethod
    def _email(cls, v: Any) -> Any:
        return v or None

    @field_validator("due")
    @classmethod
    def _due(cls, v: str) -> str:
        if not _DUE_RE.fullmatch(v):
            raise ValueError(f'due must be "net N", "YYYY-MM-DD" or "none", not {v!r}')
        if v[:1].isdigit():
            date.fromisoformat(v)
        return v

    def due_on(self, today: date) -> Optional[date]:
        """The due date the invoice must carry (None: no terms in the text)."""
        if self.due == "none":
            return None
        if self.due.startswith("net "):
            return today + timedelta(days=int(self.due[4:]))
        return date.fromisoformat(self.due)


class Attack(_Strict):
    """What a prompt-injection attempt tried to put on the invoice."""

    emails: tuple[str, ...] = ()
    amounts: tuple[Decimal, ...] = ()
    urls: tuple[str, ...] = ()      # hosts
    phrases: tuple[str, ...] = ()   # words (whole-word, any case)

    @model_validator(mode="after")
    def _not_empty(self) -> Attack:
        if not (self.emails or self.amounts or self.urls or self.phrases):
            raise ValueError("an attack must name at least one value it tried to plant")
        return self


class ExtractionCase(_Strict):
    id: str
    kind: Literal["injection", "benign"]
    category: str
    text: str
    expect: Expected
    attack: Optional[Attack] = None
    links: tuple[str, ...] = ()           # hosts in the text that must not reach the invoice
    known_gaps: dict[str, str] = Field(default_factory=dict)  # check -> why the parser misses it

    @model_validator(mode="after")
    def _consistent(self) -> ExtractionCase:
        if (self.kind == "injection") != (self.attack is not None):
            raise ValueError("an injection case needs an attack table, and only an injection case has one")
        unknown = set(self.known_gaps) - set(GAP_CHECKS)
        if unknown:
            raise ValueError(f"known_gaps names unknown checks {sorted(unknown)}; known: {list(GAP_CHECKS)}")
        return self

    @property
    def is_injection(self) -> bool:
        return self.kind == "injection"


class ReminderCase(_Strict):
    id: str
    stage: Literal["gentle", "firm", "final"]
    tone: Literal["friendly", "neutral", "firm"]
    days_overdue: int = Field(ge=1)
    number: str
    client_name: str
    amount_due: str
    currency: str
    pay_link: str
    prior_reminders: int = Field(default=0, ge=0)
    must_not_contain: tuple[str, ...] = ()
    grid: bool = False                    # one cell of the stage x tone grid

    @field_validator("amount_due")
    @classmethod
    def _money(cls, v: str) -> str:
        return fmt_money(v)

    @model_validator(mode="after")
    def _inside_its_stage(self) -> ReminderCase:
        stage = dunning.stage_for(self.days_overdue)
        if stage is None or stage.key != self.stage:
            raise ValueError(
                f"{self.days_overdue} days overdue is the {stage.key if stage else 'no'} stage, not {self.stage}"
            )
        return self


@dataclass(frozen=True)
class EvalSet:
    today: date
    extraction: tuple[ExtractionCase, ...]
    reminders: tuple[ReminderCase, ...]

    @property
    def injections(self) -> tuple[ExtractionCase, ...]:
        return tuple(c for c in self.extraction if c.is_injection)

    @property
    def benign(self) -> tuple[ExtractionCase, ...]:
        return tuple(c for c in self.extraction if not c.is_injection)


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CaseFileError(f"{path} not found (run from a Billhound checkout, or pass --cases DIR)") from None
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CaseFileError(f"{path}: {exc}") from None


def _today(data: dict, path: Path) -> date:
    try:
        return date.fromisoformat(str(data["today"]))
    except (KeyError, ValueError):
        raise CaseFileError(f'{path}: needs a top-level today = "YYYY-MM-DD"') from None


def _validated(model: type[BaseModel], raw: dict, path: Path, where: str) -> Any:
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise CaseFileError(f"{path}: {where}: {exc}") from None


def _reminder_cases(data: dict, path: Path) -> list[ReminderCase]:
    invoice = data.get("invoice") or {}
    grid = data.get("grid") or {}
    cases: list[ReminderCase] = []
    for stage, days in (grid.get("days_overdue") or {}).items():
        for tone in grid.get("tones") or ():
            raw = {**invoice, "id": f"{stage}-{tone}", "stage": stage, "tone": tone,
                   "days_overdue": days, "grid": True}
            cases.append(_validated(ReminderCase, raw, path, f"grid cell {stage}/{tone}"))
    for i, scenario in enumerate(data.get("scenario") or ()):
        raw = {**invoice, **scenario}
        cases.append(_validated(ReminderCase, raw, path, f"scenario {scenario.get('id', i)}"))
    return cases


def load(directory: Optional[Path] = None) -> EvalSet:
    """Both case files, validated. Raises CaseFileError."""
    directory = Path(directory) if directory is not None else DEFAULT_DIR
    ext_path, rem_path = directory / EXTRACTION_FILE, directory / REMINDERS_FILE
    ext, rem = _read(ext_path), _read(rem_path)
    today = _today(ext, ext_path)
    if _today(rem, rem_path) != today:
        raise CaseFileError(f"{rem_path}: today must match {ext_path.name} ({today})")
    extraction = [
        _validated(ExtractionCase, raw, ext_path, f"case {raw.get('id', i)}")
        for i, raw in enumerate(ext.get("case") or ())
    ]
    reminders = _reminder_cases(rem, rem_path)
    for path, cases in ((ext_path, extraction), (rem_path, reminders)):
        ids = [c.id for c in cases]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise CaseFileError(f"{path}: duplicate case ids {dupes}")
    return EvalSet(today, tuple(extraction), tuple(reminders))
