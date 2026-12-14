"""Environment-driven configuration.

Design rules:
- Zero required configuration: with no env vars at all, Billhound runs in
  demo mode (built-in PayPal simulator + deterministic AI fallback).
- The PayPal LIVE API is refused outright: this project is sandbox-only, so
  PAYPAL_API_BASE is allow-listed to the sandbox (or a loopback test server).
- BILLHOUND_SHARED_DEMO=1 (off by default) hardens one PayPal simulator
  instance for many visitors (see billhound.shared_demo); it is refused in
  sandbox mode, where a shared instance would act on a real PayPal account.
"""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

SANDBOX_API_BASE = "https://api-m.sandbox.paypal.com"
SANDBOX_HOST_SUFFIX = ".sandbox.paypal.com"

MODE_DEMO = "demo"
MODE_SANDBOX = "sandbox"

AI_ANTHROPIC = "anthropic"
AI_OLLAMA = "ollama"
AI_FALLBACK = "deterministic"

# Local-first: listen on loopback unless told otherwise (the Docker image sets
# BILLHOUND_HOST=0.0.0.0). PORT is the variable Render and most PaaS hosts inject.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_DATA_DIR = "data"
DB_FILENAME = "billhound.db"

#: PayPal's webhook_id: letters and digits, at most 50 (verify-webhook-signature schema).
_WEBHOOK_ID_RE = re.compile(r"[A-Za-z0-9]{1,50}")


def load_dotenv(path: str | os.PathLike = ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Never overrides real env vars."""
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    mode: str = MODE_DEMO
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    db_path: Path = field(default_factory=lambda: Path(DEFAULT_DATA_DIR) / DB_FILENAME)

    paypal_client_id: str = ""
    paypal_client_secret: str = ""
    paypal_api_base: str = SANDBOX_API_BASE
    #: The sandbox app's webhook id (`billhound webhooks register` prints it).
    #: Without it, sandbox mode refuses every webhook as unverifiable.
    paypal_webhook_id: str = ""

    ai_provider: str = AI_FALLBACK
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    ai_model: str = "claude-sonnet-5-5"
    ollama_base_url: str = ""
    ollama_model: str = "qwen3:8b"
    #: With an Anthropic key, Claude Haiku 5.5 also screens extraction input
    #: for prompt injection (ai.screen, warn-only). BILLHOUND_INJECTION_SCREEN=0
    #: turns it off.
    injection_screen: bool = True

    #: A hosted PayPal simulator instance that many visitors share: a ribbon
    #: says so, the book resets itself when idle, busy endpoints are rate limited.
    shared_demo: bool = False

    #: The MCP endpoint at /mcp (billhound.mcp_server), on unless
    #: BILLHOUND_MCP=0: an MCP client such as Claude Code drives the same book.
    mcp: bool = True

    @property
    def is_demo(self) -> bool:
        return self.mode == MODE_DEMO


def _resolve_mode(requested: str, has_paypal_creds: bool) -> str:
    requested = (requested or "auto").strip().lower()
    if requested == MODE_DEMO:
        return MODE_DEMO
    if requested == MODE_SANDBOX:
        if not has_paypal_creds:
            raise RuntimeError(
                "BILLHOUND_MODE=sandbox requires PAYPAL_CLIENT_ID and "
                "PAYPAL_CLIENT_SECRET (from a PayPal *sandbox* app)."
            )
        return MODE_SANDBOX
    # auto
    return MODE_SANDBOX if has_paypal_creds else MODE_DEMO


def _resolve_port(e: dict[str, str]) -> int:
    """BILLHOUND_PORT, else PORT (injected by Render and similar hosts), else 8787."""
    key = next((k for k in ("BILLHOUND_PORT", "PORT") if e.get(k, "").strip()), None)
    if key is None:
        return DEFAULT_PORT
    raw = e[key].strip()
    try:
        port = int(raw)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise RuntimeError(f"{key}={raw!r} is not a valid port; use a number from 1 to 65535.")
    return port


def _resolve_db_path(e: dict[str, str]) -> Path:
    """BILLHOUND_DB (an exact file) wins over BILLHOUND_DATA_DIR (its directory)."""
    db = e.get("BILLHOUND_DB", "").strip()
    if db:
        return Path(db)
    return Path(e.get("BILLHOUND_DATA_DIR", "").strip() or DEFAULT_DATA_DIR) / DB_FILENAME


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _resolve_api_base(e: dict[str, str]) -> str:
    """PAYPAL_API_BASE: the PayPal sandbox over https, or a test server on loopback.

    An allow-list, not a deny-list, so no spelling of the LIVE API gets through:
    a trailing-dot FQDN, a raw IP address, plain http or a missing scheme.
    """
    raw = e.get("PAYPAL_API_BASE", "").strip()
    if not raw:
        return SANDBOX_API_BASE
    api_base = raw.rstrip("/")
    try:
        url = urlparse(api_base)
        host = (url.hostname or "").rstrip(".")  # lowercased; "paypal.com." is paypal.com
    except ValueError:  # e.g. an unclosed IPv6 bracket
        url, host = urlparse(""), ""
    # No userinfo or backslashes: URL parsers disagree about where such a host starts.
    plain = "@" not in url.netloc and "\\" not in api_base
    if host.endswith(SANDBOX_HOST_SUFFIX):
        if url.scheme == "https" and plain:
            return api_base
    elif host == "paypal.com" or host.endswith(".paypal.com"):
        raise RuntimeError(
            f"Refusing to run against the PayPal LIVE API (PAYPAL_API_BASE={raw!r}). "
            "Billhound is a hackathon project and is sandbox-only. Use "
            f"PAYPAL_API_BASE={SANDBOX_API_BASE}"
        )
    elif url.scheme in ("http", "https") and plain and _is_loopback(host):
        return api_base  # a local fake PayPal (tests, offline development)
    raise RuntimeError(
        f"PAYPAL_API_BASE={raw!r} is not an https://*{SANDBOX_HOST_SUFFIX} URL. Billhound "
        f"is sandbox-only: use PAYPAL_API_BASE={SANDBOX_API_BASE} (or a test server on "
        "localhost)."
    )


_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})


def _resolve_flag(e: dict[str, str], key: str) -> bool:
    raw = e.get(key, "").strip()
    if raw.lower() in _TRUE:
        return True
    if raw.lower() in _FALSE:
        return False
    raise RuntimeError(f"{key}={raw[:40]!r} is not an on/off setting; use 1 (on) or 0 (off).")


def _resolve_shared_demo(e: dict[str, str], mode: str) -> bool:
    shared = _resolve_flag(e, "BILLHOUND_SHARED_DEMO")
    if shared and mode != MODE_DEMO:
        raise RuntimeError(
            "BILLHOUND_SHARED_DEMO=1 runs only in PayPal simulator mode: set BILLHOUND_MODE=demo. "
            "A shared instance has no login, so it must never act on a PayPal sandbox account."
        )
    return shared


def _resolve_webhook_id(e: dict[str, str]) -> str:
    raw = e.get("PAYPAL_WEBHOOK_ID", "").strip()
    if raw and not _WEBHOOK_ID_RE.fullmatch(raw):
        raise RuntimeError(
            f"PAYPAL_WEBHOOK_ID={raw[:60]!r} is not a PayPal webhook id (letters and digits, "
            "at most 50). `billhound webhooks register --url https://<host>/webhooks/paypal` "
            "prints the right value."
        )
    return raw


def load_settings(env: dict[str, str] | None = None) -> Settings:
    e = dict(os.environ if env is None else env)

    api_base = _resolve_api_base(e)

    client_id = e.get("PAYPAL_CLIENT_ID", "").strip()
    client_secret = e.get("PAYPAL_CLIENT_SECRET", "").strip()
    mode = _resolve_mode(e.get("BILLHOUND_MODE", "auto"), bool(client_id and client_secret))

    anthropic_key = e.get("ANTHROPIC_API_KEY", "").strip()
    ollama_base = e.get("OLLAMA_BASE_URL", "").strip()
    if anthropic_key:
        ai_provider = AI_ANTHROPIC
    elif ollama_base:
        ai_provider = AI_OLLAMA
    else:
        ai_provider = AI_FALLBACK

    return Settings(
        mode=mode,
        host=e.get("BILLHOUND_HOST", "").strip() or DEFAULT_HOST,
        port=_resolve_port(e),
        db_path=_resolve_db_path(e),
        paypal_client_id=client_id,
        paypal_client_secret=client_secret,
        paypal_api_base=api_base,
        paypal_webhook_id=_resolve_webhook_id(e),
        ai_provider=ai_provider,
        anthropic_api_key=anthropic_key,
        anthropic_base_url=e.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/"),
        ai_model=e.get("BILLHOUND_AI_MODEL", "claude-sonnet-5-5"),
        ollama_base_url=ollama_base.rstrip("/"),
        ollama_model=e.get("BILLHOUND_OLLAMA_MODEL", "qwen3:8b"),
        # On unless switched off: blank means the default, like every setting.
        injection_screen=_resolve_flag(e, "BILLHOUND_INJECTION_SCREEN") if e.get(
            "BILLHOUND_INJECTION_SCREEN", "").strip() else True,
        shared_demo=_resolve_shared_demo(e, mode),
        mcp=_resolve_flag(e, "BILLHOUND_MCP") if e.get("BILLHOUND_MCP", "").strip() else True,
    )
