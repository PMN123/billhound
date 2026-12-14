"""`billhound` / `python -m billhound`: start the app, or manage its PayPal webhook.

    billhound                                   run the app
    billhound webhooks register --url URL       subscribe URL to the Invoicing events
    billhound webhooks list                     list the sandbox app's webhooks
"""

from __future__ import annotations

import argparse
import errno
import ipaddress
import os
import socket
import sys
import threading
from typing import Optional
from urllib.parse import urlsplit

import uvicorn

from .config import load_dotenv, load_settings

WILDCARD_HOSTS = ("0.0.0.0", "::")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _browser_url(host: str, port: int) -> str:
    """The URL to open on this machine; a wildcard bind is reachable on loopback."""
    if host in WILDCARD_HOSTS:
        host = "127.0.0.1"
    elif ":" in host:  # IPv6 literal
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _bind_error(host: str, port: int) -> OSError | None:
    """Why uvicorn could not listen on host:port, or None when it can.

    Binds and releases the address the way asyncio's create_server will: every
    address the host resolves to, SO_REUSEADDR on POSIX, v6-only IPv6 sockets,
    and address families this machine lacks skipped.
    """
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    except OSError as exc:  # socket.gaierror: the host does not resolve
        return exc
    bound = False
    for family, kind, proto, _, address in set(infos):
        try:
            sock = socket.socket(family, kind, proto)
        except OSError:
            continue
        with sock:
            if os.name == "posix":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6 and hasattr(socket, "IPPROTO_IPV6"):
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            try:
                sock.bind(address)
            except OSError as exc:
                if exc.errno == errno.EADDRNOTAVAIL:
                    continue
                return exc
            bound = True
    return None if bound else OSError(errno.EADDRNOTAVAIL, "no local address to listen on")


def _bind_problem(host: str, port: int, exc: OSError) -> str:
    if exc.errno == errno.EADDRINUSE:
        other = port + 1 if port < 65535 else port - 1
        return (
            f"port {port} is already in use on {host} (another Billhound still running?). "
            f"Stop it, or set BILLHOUND_PORT to a free port, e.g. BILLHOUND_PORT={other}."
        )
    return (
        f"cannot listen on {host}:{port}: {exc.strerror or exc}. "
        "Check BILLHOUND_HOST and BILLHOUND_PORT."
    )


def _sandbox_auth_problem(gateway: object) -> str | None:
    """Fetch one OAuth token now, so bad sandbox keys show up in this terminal.

    The gateway is lazy: without this, a wrong secret surfaces only as error
    toasts in the browser. Never fatal; a good token stays cached for the app.
    """
    from .paypal.base import PayPalError
    from .paypal.client import SandboxPayPal

    if not isinstance(gateway, SandboxPayPal):
        return None
    try:
        gateway._bearer_token()
    except PayPalError as exc:
        return (
            f"PayPal sandbox check failed ({exc.name}): {exc.message.rstrip('.')}. Billhound "
            "is starting anyway, but PayPal calls will fail until this is fixed (then restart)."
        )
    return None


def _check_ai_in_background(provider: object) -> Optional[threading.Thread]:
    """Ask the AI provider once whether its key and model work, without
    generating anything and without delaying startup, so the header pill reads
    "Claude connected" or "AI unavailable (HTTP 401)" from the first page load.
    A failure is one warning line (status and error type) and never stops the
    app; keyless runs skip it."""
    check = getattr(provider, "check", None)
    if provider is None or check is None:
        return None
    thread = threading.Thread(target=check, name="billhound-ai-check", daemon=True)
    thread.start()
    return thread


def main() -> None:
    load_dotenv()
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"billhound: {exc}", file=sys.stderr)
        raise SystemExit(2)
    # Check the port before announcing a URL that nothing would be listening on.
    bind_error = _bind_error(settings.host, settings.port)
    if bind_error is not None:
        problem = _bind_problem(settings.host, settings.port, bind_error)
        print(f"billhound: {problem}", file=sys.stderr)
        raise SystemExit(2)

    # Imported here so config errors surface before the web stack loads.
    from .api import create_app

    app = create_app(settings)
    auth_problem = None if settings.is_demo else _sandbox_auth_problem(app.state.billhound.gateway)
    _check_ai_in_background(app.state.billhound.provider)
    banner_mode = "PAYPAL SIMULATOR (built in, no keys)" if settings.is_demo else "PAYPAL SANDBOX"
    ai = settings.ai_provider
    print(f"\n  Billhound 🐕  mode={banner_mode}  ai={ai}")
    if settings.shared_demo:
        from .shared_demo import IDLE_RESET_MINUTES

        print(
            f"  shared demo: resets itself after {IDLE_RESET_MINUTES} idle minutes; "
            "busy endpoints are rate limited"
        )
    everywhere = "  (listening on all interfaces)" if settings.host in WILDCARD_HOSTS else ""
    url = _browser_url(settings.host, settings.port)
    lines = [f"  {url}{everywhere}"]
    if settings.mcp:
        from .mcp_server import MCP_PATH

        lines.append(f"  MCP endpoint: {url}{MCP_PATH}  (claude mcp add --transport http billhound {url}{MCP_PATH})")
    # flush: stdout redirected to a file or pipe is block-buffered, and nothing
    # else flushes it while uvicorn runs (a SIGTERM even skips the exit flush).
    print("\n".join(lines) + "\n", flush=True)
    if auth_problem:
        print(f"billhound: warning: {auth_problem}", file=sys.stderr)
    if not settings.is_demo and settings.host not in LOOPBACK_HOSTS:
        print(
            f"billhound: warning: PayPal sandbox mode is listening on {settings.host} and "
            "Billhound has no login; anyone who can reach this port can act on your "
            "sandbox account.",
            file=sys.stderr,
        )
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")


# --------------------------------------------------------------- webhooks --
def _is_private_host(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified


def webhook_url_problem(url: str) -> Optional[str]:
    """Why PayPal could not deliver to ``url`` (None: it can).

    PayPal posts only to public HTTPS URLs on port 443, and Billhound listens
    on exactly /webhooks/paypal (a trailing slash would be a redirect, which a
    webhook delivery does not follow).
    """
    from .paypal.webhooks import WEBHOOK_PATH

    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return f"{url!r} is not a URL"
    if parts.scheme != "https":
        return "PayPal delivers webhooks over HTTPS only: the URL must start with https://"
    host = (parts.hostname or "").rstrip(".")
    if not host:
        return f"{url!r} has no host name"
    if port not in (None, 443):
        return (
            f"PayPal delivers webhooks to port 443 only, not {port}: put an HTTPS tunnel "
            "or proxy on 443 in front of Billhound"
        )
    if _is_private_host(host):
        return (
            f"PayPal cannot reach {host}: give it a public HTTPS URL, such as a cloudflared "
            "or ngrok tunnel to this machine"
        )
    if not parts.path.endswith(WEBHOOK_PATH):
        hint = "drop the trailing slash" if parts.path.rstrip("/").endswith(WEBHOOK_PATH) else (
            f"e.g. https://{host}{WEBHOOK_PATH}"
        )
        return f"the URL must end in {WEBHOOK_PATH}, where Billhound listens ({hint})"
    if len(url) > 2048:
        return "the URL is longer than PayPal accepts (2048 characters)"
    return None


def _event_names(hook: dict) -> list[str]:
    types = hook.get("event_types")
    names = [t.get("name") for t in types if isinstance(t, dict)] if isinstance(types, list) else []
    return [str(n) for n in names if n]


def _register_webhook(gateway, url: str, configured: str) -> int:
    from .paypal.base import PayPalError
    from .paypal.webhooks import INVOICE_EVENT_TYPES

    try:
        hook = gateway.create_webhook(url, INVOICE_EVENT_TYPES)
        print(f"Registered PayPal webhook {hook['id']} for {url}")
    except PayPalError as exc:
        if exc.name == "WEBHOOK_NUMBER_LIMIT_EXCEEDED":
            exc.message += (
                " (PayPal allows 10 per app: delete one under Apps & Credentials -> your app ->"
                " Webhooks, then register again; `billhound webhooks list` shows them)"
            )
        if exc.name != "WEBHOOK_URL_ALREADY_EXISTS":
            raise
        same = [h for h in gateway.list_webhooks() if str(h.get("url", "")).rstrip("/") == url.rstrip("/")]
        if not same or not same[0].get("id"):
            raise
        hook = same[0]
        print(f"PayPal already has webhook {hook['id']} for {url}; keeping it")
    names = _event_names(hook)
    print(f"Events: {', '.join(names) or '(none listed)'}")
    missing = [] if "*" in names else [n for n in INVOICE_EVENT_TYPES if n not in names]
    if missing:
        print(
            f"billhound: warning: this webhook does not get {', '.join(missing)}; delete it in "
            "the developer dashboard and register again",
            file=sys.stderr,
        )
    if configured and configured != hook["id"]:
        print(
            f"billhound: warning: PAYPAL_WEBHOOK_ID is {configured} now; replace it with the line below",
            file=sys.stderr,
        )
    print("Put this line in .env, then restart Billhound:")
    print(f"PAYPAL_WEBHOOK_ID={hook['id']}", flush=True)
    return 0


def _list_webhooks(gateway, configured: str) -> int:
    hooks = gateway.list_webhooks()
    if not hooks:
        print(
            "This sandbox app has no webhooks yet. Register one with:\n"
            "  billhound webhooks register --url https://<public host>/webhooks/paypal"
        )
        return 0
    for hook in hooks:
        mark = "  <- PAYPAL_WEBHOOK_ID" if configured and hook.get("id") == configured else ""
        print(f"{hook.get('id')}  {hook.get('url')}  ({len(_event_names(hook))} event types){mark}")
    return 0


def webhooks_command(args: argparse.Namespace, *, transport=None) -> int:
    """`billhound webhooks register|list` against the configured sandbox app.

    Uses the same PAYPAL_* settings as the app (so the LIVE API stays refused),
    because a webhook only hears about invoices its own REST app creates.
    Returns the exit status: 0 done, 1 PayPal refused, 2 bad setup or URL.
    """
    from .paypal.base import PayPalError
    from .paypal.client import SandboxPayPal

    load_dotenv()
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"billhound: {exc}", file=sys.stderr)
        return 2
    url = (getattr(args, "url", "") or "").strip()
    if args.action == "register":
        problem = webhook_url_problem(url)
        if problem:
            print(f"billhound: {problem}", file=sys.stderr)
            return 2
    if not (settings.paypal_client_id and settings.paypal_client_secret):
        print(
            "billhound: webhooks belong to a PayPal sandbox app: set PAYPAL_CLIENT_ID and "
            "PAYPAL_CLIENT_SECRET (the app that creates your invoices) first.",
            file=sys.stderr,
        )
        return 2
    gateway = SandboxPayPal(
        settings.paypal_client_id,
        settings.paypal_client_secret,
        settings.paypal_api_base,
        transport=transport,
    )
    try:
        if args.action == "register":
            return _register_webhook(gateway, url, settings.paypal_webhook_id)
        return _list_webhooks(gateway, settings.paypal_webhook_id)
    except PayPalError as exc:
        print(f"billhound: PayPal refused that ({exc.name}): {exc.message}", file=sys.stderr)
        return 1
    finally:
        gateway.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="billhound",
        description="With no arguments, run Billhound. `webhooks` manages the PayPal sandbox "
        "webhook that tells it when a client pays.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    hooks = commands.add_parser(
        "webhooks",
        help="register or list the sandbox app's webhook",
        description="Manage the webhook on the PayPal sandbox app in PAYPAL_CLIENT_ID.",
    )
    actions = hooks.add_subparsers(dest="action", metavar="ACTION", required=True)
    register = actions.add_parser(
        "register",
        help="subscribe a public URL to the six Invoicing events; prints PAYPAL_WEBHOOK_ID",
    )
    register.add_argument(
        "--url",
        required=True,
        help="public HTTPS URL ending in /webhooks/paypal, e.g. "
        "https://<name>.trycloudflare.com/webhooks/paypal",
    )
    actions.add_parser("list", help="list the sandbox app's webhooks")
    return parser


def cli(argv: Optional[list[str]] = None, *, transport=None) -> None:
    """The `billhound` console script: no arguments runs the app (main)."""
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        main()
        return
    parsed = _parser().parse_args(args)
    if parsed.command == "webhooks":
        raise SystemExit(webhooks_command(parsed, transport=transport))
    _parser().print_usage(sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    cli()
