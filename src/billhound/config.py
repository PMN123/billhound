"""Environment-driven configuration.

Design rules:
- Zero required configuration: with no env vars at all, Billhound runs in
  demo mode (built-in PayPal simulator + deterministic AI fallback).
- The PayPal LIVE API is refused outright: this project is sandbox-only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

SANDBOX_API_BASE = "https://api-m.sandbox.paypal.com"

MODE_DEMO = "demo"
MODE_SANDBOX = "sandbox"

AI_ANTHROPIC = "anthropic"
AI_OLLAMA = "ollama"
AI_FALLBACK = "deterministic"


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
    port: int = 8787
    db_path: Path = field(default_factory=lambda: Path("data/billhound.db"))

    paypal_client_id: str = ""
    paypal_client_secret: str = ""
    paypal_api_base: str = SANDBOX_API_BASE

    ai_provider: str = AI_FALLBACK
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    ai_model: str = "claude-sonnet-5-5"
    ollama_base_url: str = ""
    ollama_model: str = "qwen3:8b"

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


def load_settings(env: dict[str, str] | None = None) -> Settings:
    e = dict(os.environ if env is None else env)

    api_base = e.get("PAYPAL_API_BASE", SANDBOX_API_BASE).rstrip("/")
    # Refuse ANY paypal.com host that is not a *.sandbox.paypal.com one —
    # this catches api-m.paypal.com, api.paypal.com, and case variants alike.
    host = (urlparse(api_base).hostname or "").lower()
    if host.endswith("paypal.com") and not host.endswith(".sandbox.paypal.com"):
        raise RuntimeError(
            "Refusing to run against the PayPal LIVE API. Billhound is a "
            "hackathon project and is sandbox-only. Use "
            f"PAYPAL_API_BASE={SANDBOX_API_BASE}"
        )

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
        port=int(e.get("BILLHOUND_PORT", "8787")),
        db_path=Path(e.get("BILLHOUND_DB", "data/billhound.db")),
        paypal_client_id=client_id,
        paypal_client_secret=client_secret,
        paypal_api_base=api_base,
        ai_provider=ai_provider,
        anthropic_api_key=anthropic_key,
        anthropic_base_url=e.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/"),
        ai_model=e.get("BILLHOUND_AI_MODEL", "claude-sonnet-5-5"),
        ollama_base_url=ollama_base.rstrip("/"),
        ollama_model=e.get("BILLHOUND_OLLAMA_MODEL", "qwen3:8b"),
    )
