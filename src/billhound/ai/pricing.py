"""What a Claude call costs, estimated from a dated list-price table.

An estimate, never a bill: first-party Claude API list prices in USD per
million tokens, as the claude-api skill's model table gave them on
PRICES_AS_OF. Prices change; Anthropic's pricing page and your invoice are
the real figures. Billhound sends no cache_control, so every input token is
priced at the plain input rate. Money is Decimal end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Optional

PRICES_AS_OF = "2026-10-06"

_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class Price:
    input: Decimal   # USD per million input tokens
    output: Decimal  # USD per million output tokens


PRICES: dict[str, Price] = {
    "claude-sonnet-5-5": Price(Decimal("2.00"), Decimal("10.00")),
    "claude-haiku-5-5": Price(Decimal("0.10"), Decimal("0.50")),
    "claude-opus-5-5": Price(Decimal("4.00"), Decimal("20.00")),
    # Where the Claude API's server-side refusal fallback (fallbacks="default")
    # can hand a declined request: Sonnet 5.5 to Sonnet 5, Opus 5.5 to Opus 5
    # or Opus 4.8. Same table, same date.
    "claude-sonnet-5": Price(Decimal("2.00"), Decimal("10.00")),
    "claude-opus-5": Price(Decimal("5.00"), Decimal("25.00")),
    "claude-opus-4-8": Price(Decimal("5.00"), Decimal("25.00")),
}

#: Claude Haiku 5.5 bills a prompt over 100K tokens on a higher rate card.
#: Billhound's prompts are a few thousand tokens; this keeps the math right anyway.
LONG_PROMPT: dict[str, tuple[int, Price]] = {
    "claude-haiku-5-5": (100_000, Price(Decimal("0.50"), Decimal("2.50"))),
}


def price_for(model: str, input_tokens: int) -> Optional[Price]:
    """The rate card one request is billed on, or None with no price on file."""
    long_prompt = LONG_PROMPT.get(model)
    if long_prompt is not None and input_tokens > long_prompt[0]:
        return long_prompt[1]
    return PRICES.get(model)


def estimate(parts: Iterable[tuple[str, int, int]]) -> Optional[Decimal]:
    """USD for (model, input tokens, output tokens) parts, summed exactly.

    None if any part's model has no price on file: a partial sum would read
    as the whole cost.
    """
    total = Decimal(0)
    for model, input_tokens, output_tokens in parts:
        price = price_for(model, input_tokens)
        if price is None:
            return None
        total += (Decimal(input_tokens) * price.input + Decimal(output_tokens) * price.output) / _MILLION
    return total


def as_text(cost: Decimal) -> str:
    """A cost as stored and served: plain decimal notation, no trailing zeros."""
    return format(cost.normalize(), "f") if cost else "0"
