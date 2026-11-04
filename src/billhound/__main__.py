"""`billhound` / `python -m billhound` — start the app."""

from __future__ import annotations

import sys

import uvicorn

from .config import load_dotenv, load_settings


def main() -> None:
    load_dotenv()
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"billhound: {exc}", file=sys.stderr)
        raise SystemExit(2)

    # Imported here so config errors surface before the web stack loads.
    from .api import create_app

    app = create_app(settings)
    banner_mode = "DEMO (built-in PayPal simulator)" if settings.is_demo else "PAYPAL SANDBOX"
    ai = settings.ai_provider
    print(f"\n  Billhound 🐕  mode={banner_mode}  ai={ai}")
    print(f"  http://127.0.0.1:{settings.port}\n")
    uvicorn.run(app, host="127.0.0.1", port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
