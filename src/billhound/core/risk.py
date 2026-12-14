"""Client payment-risk scoring.

Transparent by design: no opaque ML, just a documented formula the user can
explain to themselves (and we can explain to judges). Higher score = safer.

    score = 100
            - lateness_penalty      (how late they pay, up to 40)
            - late_ratio_penalty    (how often they pay late, up to 30)
            - exposure_penalty      (overdue money at risk right now, up to 20)
            - nag_penalty           (reminders sent on invoices still being chased, up to 10)

A brand-new client with no settled history starts at 75 ("B") instead of
100 — unknown, not trusted blindly. The exposure and nag penalties come off
that 75, so a newcomer with an overdue invoice always scores below a current
one.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

#: Starting score for a client with no settled history (grade "B").
UNKNOWN_CLIENT_SCORE = 75

GRADES = (
    (85, "A"),
    (70, "B"),
    (55, "C"),
    (40, "D"),
    (0, "F"),
)


def grade_for(score: int) -> str:
    for cutoff, grade in GRADES:
        if score >= cutoff:
            return grade
    return "F"


@dataclass(frozen=True)
class ScoreTerms:
    """The formula's terms for one client: where it starts and each penalty,
    in points. ``score`` is what they add up to, rounded and clamped, so a
    breakdown shown to the user can never disagree with the grade."""

    base: float
    lateness: float
    late_ratio: float
    exposure: float
    reminders: float

    @property
    def score(self) -> int:
        raw = self.base - self.lateness - self.late_ratio - self.exposure - self.reminders
        return max(0, min(100, round(raw)))


def score_client(
    *,
    settled_count: int,
    late_ratio: float,
    avg_days_late: float,
    overdue_outstanding: Decimal,
    total_billed: Decimal,
    open_reminder_count: int,
    ratio_sample: int | None = None,
) -> int:
    """Score a client 0-100 (higher = safer) with the formula above.
    See :func:`score_terms` for the arguments; this is its total."""
    return score_terms(
        settled_count=settled_count,
        late_ratio=late_ratio,
        avg_days_late=avg_days_late,
        overdue_outstanding=overdue_outstanding,
        total_billed=total_billed,
        open_reminder_count=open_reminder_count,
        ratio_sample=ratio_sample,
    ).score


def score_terms(
    *,
    settled_count: int,
    late_ratio: float,
    avg_days_late: float,
    overdue_outstanding: Decimal,
    total_billed: Decimal,
    open_reminder_count: int,
    ratio_sample: int | None = None,
) -> ScoreTerms:
    """Each term of a client's score (the formula above), in points.

    Args:
        settled_count: Paid invoices on record. Zero means an unknown client,
            who starts from :data:`UNKNOWN_CLIENT_SCORE` instead of 100.
        late_ratio: Share (0..1) of the measured settled invoices paid late.
        avg_days_late: Mean lateness, in days, of the late payments.
        overdue_outstanding: Money overdue right now.
        total_billed: Everything actually billed to the client; the
            denominator of the exposure share.
        open_reminder_count: Reminders already sent on invoices still being
            chased.
        ratio_sample: How many settled invoices ``late_ratio`` was measured
            over (only those with a due date can be late). Defaults to
            ``settled_count``.
    """
    if settled_count > 0:
        base = 100.0
        lateness_penalty = min(40.0, max(0.0, avg_days_late) * 2.5)
        # Laplace-smoothed: one late payment out of one shouldn't read as
        # "always late" — shrink the ratio toward 0 until there's real
        # history, measured by the ratio's own sample size.
        n = settled_count if ratio_sample is None else max(0, ratio_sample)
        smoothed_ratio = (min(1.0, max(0.0, late_ratio)) * n) / (n + 2)
        late_ratio_penalty = 30.0 * smoothed_ratio
    else:
        # Unknown client: no payment history to judge, so take the exposure
        # and nag penalties off the cautious prior, never off 100.
        base = float(UNKNOWN_CLIENT_SCORE)
        lateness_penalty = late_ratio_penalty = 0.0

    if total_billed > 0:
        exposure_share = float(overdue_outstanding / total_billed)
    else:
        exposure_share = 1.0 if overdue_outstanding > 0 else 0.0
    exposure_penalty = 20.0 * min(1.0, max(0.0, exposure_share))

    nag_penalty = min(10.0, 2.0 * max(0, open_reminder_count))

    return ScoreTerms(
        base=base,
        lateness=lateness_penalty,
        late_ratio=late_ratio_penalty,
        exposure=exposure_penalty,
        reminders=nag_penalty,
    )
