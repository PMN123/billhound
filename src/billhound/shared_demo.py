"""Guards for one hosted PayPal simulator instance that many visitors share.

On with BILLHOUND_SHARED_DEMO=1 (PayPal simulator mode only; off by default):

- Idle auto-reset. After IDLE_RESET_MINUTES without a request, the next
  request first puts the simulated book back to its seeded state, settings
  included, and only then is served. A health check or an open tab's status
  poll can be that request, so an unattended instance still resets on time,
  but neither counts as activity itself (IDLE_EXEMPT): Render and the Docker
  HEALTHCHECK poll GET /api/status, and every open tab polls it every few
  seconds. Only a book something has changed (a POST, PUT, PATCH or DELETE
  since the last reset) is reset: reading one, or an open tab reloading after
  a reset, never sets off another.
- Rate limits. A sliding one-minute window per group of busy or costly
  endpoints (LIMITS), global across visitors. It is never keyed on
  X-Forwarded-For, which any client can forge behind Render's proxy. Over the
  limit: 429 RATE_LIMITED with Retry-After, in the API's error envelope.
- Honesty. GET /api/status reports all of this under "shared_demo", and the
  UI shows a ribbon saying the instance is shared and resets when idle.

Time here is real elapsed time (time.monotonic), not the demo's virtual
Clock: idleness is about people, the virtual clock is about invoices.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import parse_qs

from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send

from .paypal.webhooks import WEBHOOK_PATH

log = logging.getLogger("billhound.shared_demo")

IDLE_RESET_MINUTES = 30

#: Endpoint group -> (requests, per seconds, what the group does). Sized for a
#: few judges clicking at once; the "ai" and "chase_queue" groups also bound
#: what a capped Anthropic key can be made to spend.
LIMITS: dict[str, tuple[int, int, str]] = {
    "demo": (20, 60, "time travel, resets and simulated payments"),
    "ai": (20, 60, "AI drafting (extraction, commands, redrafts, brief regeneration)"),
    "chase_queue": (30, 60, "chase queue loads (each may draft reminders)"),
    "chase_run": (10, 60, "autopilot runs"),
    "webhook": (60, 60, "webhook deliveries"),
}

#: Requests that are not a person using the app: health checks and the UI's
#: own status poll. They never keep the book "in use".
IDLE_EXEMPT = frozenset({("GET", "/api/status"), ("HEAD", "/api/status")})
#: Methods that only read: activity, but they leave the book as it was.
_READS = frozenset({"GET", "HEAD", "OPTIONS"})

_REDRAFT_RE = re.compile(r"^/api/chase/[^/]+/redraft$")
_TRUE = frozenset({"1", "true", "yes", "on"})


def group_for(method: str, path: str, query: bytes = b"") -> Optional[str]:
    """Which rate-limit group a request belongs to (None: not limited)."""
    if method == "POST":
        if path.startswith("/api/demo/"):
            return "demo"
        if path in ("/api/invoices/extract", "/api/command") or _REDRAFT_RE.match(path):
            return "ai"
        if path == "/api/chase/run":
            return "chase_run"
        if path == WEBHOOK_PATH:
            return "webhook"
    elif method == "GET":
        if path == "/api/chase/queue":
            return "chase_queue"
        if path == "/api/brief":
            force = parse_qs(query.decode("latin-1")).get("force", [""])[-1]
            if force.strip().lower() in _TRUE:  # a cached brief costs nothing
                return "ai"
    return None


class RateLimiter:
    """In-memory sliding-window counts, one window per endpoint group."""

    def __init__(self, limits: dict[str, tuple[int, int, str]], clock: Callable[[], float]) -> None:
        self.limits = dict(limits)
        self.clock = clock
        self._hits: dict[str, deque[float]] = {group: deque() for group in self.limits}
        self._lock = threading.Lock()

    def hit(self, group: str) -> float:
        """Count one request: 0.0 when it may proceed, else the seconds until
        one may (a refused request is not counted)."""
        limit, window, _ = self.limits[group]
        with self._lock:
            now = self.clock()
            hits = self._hits[group]
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                return hits[0] + window - now
            hits.append(now)
            return 0.0


class SharedDemo:
    """Activity, idle resets and rate limits for one app.

    ``reset`` puts the book back to its seeded state; it is called at most
    once per idle period, from a worker thread.
    """

    def __init__(
        self,
        reset: Callable[[], object],
        *,
        idle_minutes: int = IDLE_RESET_MINUTES,
        limits: Optional[dict[str, tuple[int, int, str]]] = None,
        clock: Optional[Callable[[], float]] = None,
        fresh: bool = False,
    ) -> None:
        self.clock = clock or time.monotonic
        self.idle_seconds = idle_minutes * 60
        self.limiter = RateLimiter(LIMITS if limits is None else limits, lambda: self.clock())
        self._reset = reset
        self._lock = threading.Lock()
        self.last_activity = self.clock()
        # A book seeded by this very start is fresh; otherwise the database may
        # still hold an earlier visitor's book (a restart that kept its disk).
        self.book_changed = not fresh
        self.idle_resets = 0
        self.last_idle_reset_at: Optional[str] = None

    def saw_request(self, method: str, path: str) -> None:
        """Someone is using the app (background polls excepted): the idle timer
        restarts, and a write may have changed the book."""
        if (method, path) in IDLE_EXEMPT:
            return
        self.last_activity = self.clock()
        if method not in _READS:
            self.book_changed = True

    def book_was_reset(self) -> None:
        """Any reset (the ribbon's button included) leaves a fresh book."""
        self.book_changed = False

    def reset_due(self) -> bool:
        return self.book_changed and self.clock() - self.last_activity >= self.idle_seconds

    def reset_if_idle(self) -> bool:
        """Reset the book if it has sat idle long enough. Thread-safe: of two
        requests that both find it due, one resets and the other waits for it."""
        with self._lock:
            if not self.reset_due():
                return False
            try:
                self._reset()
            except Exception as exc:  # noqa: BLE001 - never fail the request that found it
                log.warning("billhound: shared demo idle reset failed: %s", type(exc).__name__)
                self.last_activity = self.clock()  # try again after another idle period
                return False
            self.book_was_reset()
            self.last_activity = self.clock()
            self.idle_resets += 1
            self.last_idle_reset_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            return True

    def status(self) -> dict:
        """For GET /api/status (cheap: no I/O)."""
        return {
            "idle_reset_minutes": self.idle_seconds // 60,
            "idle_resets": self.idle_resets,
            "last_idle_reset_at": self.last_idle_reset_at,
            "limits": {
                group: {"requests": n, "per_seconds": window, "covers": what}
                for group, (n, window, what) in self.limiter.limits.items()
            },
        }


def limit_message(group: str, limits: dict[str, tuple[int, int, str]], retry_after: int) -> str:
    n, window, what = limits[group]
    per = "a minute" if window == 60 else f"per {window} seconds"
    return (
        f"Shared demo limit: {n} requests {per} for {what}, across all visitors. "
        f"Try again in {retry_after} s."
    )


class SharedDemoGuard:
    """Pure ASGI middleware applying SharedDemo to every HTTP request.

    ``refuse(status, name, message, headers=...)`` builds the API's error
    response, so a 429 reads like every other error the UI shows.
    """

    def __init__(self, app: ASGIApp, *, shared: SharedDemo, refuse: Callable[..., object]) -> None:
        self.app = app
        self.shared = shared
        self.refuse = refuse

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        shared = self.shared
        if shared.reset_due():
            await run_in_threadpool(shared.reset_if_idle)
        method, path = scope["method"], scope["path"]
        shared.saw_request(method, path)
        group = group_for(method, path, scope.get("query_string", b""))
        if group is not None:
            wait = shared.limiter.hit(group)
            if wait > 0:
                retry_after = max(1, math.ceil(wait))
                response = self.refuse(
                    429,
                    "RATE_LIMITED",
                    limit_message(group, shared.limiter.limits, retry_after),
                    headers={"Retry-After": str(retry_after)},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
