"""Time abstraction.

Demo mode supports "time travel" (advancing the app's idea of *today* by N
days) so the escalation story can be demonstrated in seconds. Sandbox mode
always runs at real time — the API layer refuses to advance the clock there.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta


class Clock:
    def __init__(self, offset_days: int = 0) -> None:
        self.offset_days = int(offset_days)

    def now(self) -> datetime:
        # Local, timezone-aware: "today" must match the calendar on the
        # user's wall, not UTC's (a 9 pm demo shouldn't say tomorrow's date).
        return datetime.now().astimezone() + timedelta(days=self.offset_days)

    def today(self) -> date:
        return self.now().date()

    def advance(self, days: int) -> int:
        """Move demo time forward (never backward). Returns new offset."""
        if days < 0:
            raise ValueError("the demo clock only moves forward")
        self.offset_days += int(days)
        return self.offset_days

    def reset(self) -> None:
        self.offset_days = 0
