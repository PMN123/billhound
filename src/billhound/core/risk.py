"""Client payment-risk scoring.

Transparent by design: no opaque ML, just a documented formula the user can
explain to themselves (and we can explain to judges). Higher score = safer.

    score = 100
            - lateness_penalty      (how late they pay, up to 40)
            - late_ratio_penalty    (how often they pay late, up to 30)
            - exposure_penalty      (overdue money at risk right now, up to 20)
            - nag_penalty           (reminders already sent on open invoices, up to 10)

A brand-new client with no settled history starts at 75 ("B") — unknown,
not trusted blindly.
"""

from __future__ import annotations

from decimal import Decimal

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


def score_client(
    *,
    settled_count: int,
    late_ratio: float,
    avg_days_late: float,
    overdue_outstanding: Decimal,
    total_billed: Decimal,
    open_reminder_count: int,
) -> int:
    if settled_count == 0 and open_reminder_count == 0 and overdue_outstanding <= 0:
        return 75  # unknown client

    lateness_penalty = min(40.0, max(0.0, avg_days_late) * 2.5)
    # Laplace-smoothed: one late payment out of one shouldn't read as "always
    # late" — shrink the ratio toward 0 until there's real history.
    smoothed_ratio = (min(1.0, max(0.0, late_ratio)) * settled_count) / (settled_count + 2)
    late_ratio_penalty = 30.0 * smoothed_ratio

    if total_billed > 0:
        exposure_share = float(overdue_outstanding / total_billed)
    else:
        exposure_share = 1.0 if overdue_outstanding > 0 else 0.0
    exposure_penalty = 20.0 * min(1.0, max(0.0, exposure_share))

    nag_penalty = min(10.0, 2.0 * max(0, open_reminder_count))

    score = 100.0 - lateness_penalty - late_ratio_penalty - exposure_penalty - nag_penalty
    return max(0, min(100, round(score)))
