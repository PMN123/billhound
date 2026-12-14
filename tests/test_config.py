"""Hosting config: where Billhound listens and where its SQLite file lives.

Locally nothing changes (loopback, port 8787, ./data). On a host such as Render
the image sets BILLHOUND_HOST / BILLHOUND_DATA_DIR and the platform injects PORT.
"""

from __future__ import annotations

import errno
import io
import re
import socket
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import billhound.__main__ as entry
from billhound.api import create_app
from billhound.config import SANDBOX_API_BASE, load_dotenv, load_settings
from billhound.paypal.base import PayPalError
from billhound.paypal.client import SandboxPayPal

ROOT = Path(__file__).resolve().parents[1]
REAL_BIND_ERROR = entry._bind_error
# Everything load_settings reads (and so everything a .env file can set).
ENV_KEYS = (
    "BILLHOUND_HOST", "BILLHOUND_PORT", "PORT", "BILLHOUND_DB", "BILLHOUND_DATA_DIR",
    "BILLHOUND_MODE", "PAYPAL_CLIENT_ID", "PAYPAL_CLIENT_SECRET", "PAYPAL_API_BASE", "PAYPAL_WEBHOOK_ID",
    "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "BILLHOUND_AI_MODEL",
    "OLLAMA_BASE_URL", "BILLHOUND_OLLAMA_MODEL", "BILLHOUND_SHARED_DEMO", "BILLHOUND_INJECTION_SCREEN",
    "BILLHOUND_MCP",
)


# ---------------------------------------------------------------- settings --
def test_defaults_stay_local_first():
    s = load_settings({})
    assert s.host == "127.0.0.1"
    assert s.port == 8787
    assert s.db_path == Path("data/billhound.db")


def test_host_comes_from_env():
    assert load_settings({"BILLHOUND_HOST": "0.0.0.0"}).host == "0.0.0.0"


def test_platform_port_is_honored():
    # Render (like most PaaS hosts) injects PORT and routes traffic to it.
    assert load_settings({"PORT": "10000"}).port == 10000


def test_billhound_port_beats_platform_port():
    assert load_settings({"BILLHOUND_PORT": "9000", "PORT": "10000"}).port == 9000


def test_blank_values_fall_back_to_defaults():
    s = load_settings(
        {"BILLHOUND_HOST": " ", "BILLHOUND_PORT": "", "PORT": "10000", "BILLHOUND_DB": ""}
    )
    assert s.host == "127.0.0.1"
    assert s.port == 10000
    assert s.db_path == Path("data/billhound.db")


@pytest.mark.parametrize(
    "key, value",
    [
        ("PORT", "web"), ("PORT", "-1"), ("PORT", "²"),
        ("BILLHOUND_PORT", "0"), ("BILLHOUND_PORT", "65536"),
    ],
)
def test_bad_port_is_a_config_error_naming_the_variable(key, value):
    with pytest.raises(RuntimeError, match=f"^{key}="):
        load_settings({key: value})


def test_data_dir_holds_the_database():
    s = load_settings({"BILLHOUND_DATA_DIR": "/tmp/billhound"})
    assert s.db_path == Path("/tmp/billhound/billhound.db")


def test_explicit_db_file_beats_data_dir():
    s = load_settings({"BILLHOUND_DATA_DIR": "/tmp/billhound", "BILLHOUND_DB": "/srv/bh.db"})
    assert s.db_path == Path("/srv/bh.db")


# --------------------------------------------------------- PayPal API base --
@pytest.mark.parametrize(
    "base",
    [
        "https://api-m.paypal.com.",  # the live host as a trailing-dot FQDN
        "https://API-M.PAYPAL.COM.:443/",
        "http://api-m.paypal.com.",  # ...in cleartext, where TLS cannot stop the call
        "https://www.paypal.com",
        "https://api-m.sandbox.paypal.com\\@api-m.paypal.com",  # userinfo, live host
    ],
)
def test_every_spelling_of_the_live_api_is_refused(base):
    with pytest.raises(RuntimeError, match="LIVE"):
        load_settings({"PAYPAL_API_BASE": base})


@pytest.mark.parametrize(
    "base",
    [
        "api-m.sandbox.paypal.com",  # no scheme
        "api-m.paypal.com",
        "http://api-m.sandbox.paypal.com",  # the sandbox, but in cleartext
        "https://151.101.1.21",  # a raw IP says nothing about whose API it is
        "https://paypal-proxy.example.com",
        "https://user@api-m.sandbox.paypal.com",
        "https://api-m.paypal.com\\@api-m.sandbox.paypal.com",
        "ftp://localhost",
        "http://[::1",
    ],
)
def test_anything_but_the_sandbox_or_a_loopback_server_is_refused(base):
    with pytest.raises(RuntimeError, match=r"^PAYPAL_API_BASE=.* sandbox-only"):
        load_settings({"PAYPAL_API_BASE": base})


@pytest.mark.parametrize(
    "base, expected",
    [
        ("https://api-m.sandbox.paypal.com/", SANDBOX_API_BASE),
        ("https://api.sandbox.paypal.com", "https://api.sandbox.paypal.com"),
        ("http://127.0.0.1:9999", "http://127.0.0.1:9999"),  # a local fake PayPal
        ("http://[::1]:9999", "http://[::1]:9999"),
        ("", SANDBOX_API_BASE),  # blank, like every other setting, means the default
    ],
)
def test_sandbox_and_loopback_api_bases_are_allowed(base, expected):
    assert load_settings({"PAYPAL_API_BASE": base}).paypal_api_base == expected


# ------------------------------------------------------------- entry point --
@pytest.fixture()
def clean_env(monkeypatch):
    """No config variables set; each is restored afterwards, even one a .env load set."""
    for key in ENV_KEYS:
        monkeypatch.setenv(key, "")  # records the real value for teardown...
        monkeypatch.delenv(key)  # ...so a later load_dotenv() write is undone too
    return monkeypatch


@pytest.fixture()
def run_main(clean_env, monkeypatch, tmp_path):
    """Run `billhound` in a clean env; return the kwargs it hands to uvicorn."""
    monkeypatch.chdir(tmp_path)  # no stray .env gets loaded
    monkeypatch.setenv("BILLHOUND_DATA_DIR", str(tmp_path / "data"))
    # Hermetic: no matter who holds this machine's 8787, and never any PayPal traffic.
    monkeypatch.setattr(entry, "_bind_error", lambda host, port: None)
    monkeypatch.setattr(SandboxPayPal, "_bearer_token", lambda self, **kw: "test-token")
    calls: list[dict] = []
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: calls.append(kw))

    def _run(**env: str) -> dict:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        entry.main()
        return calls[-1]

    return _run


def test_main_binds_loopback_by_default(run_main, capsys, tmp_path):
    kw = run_main()
    assert (kw["host"], kw["port"]) == ("127.0.0.1", 8787)
    assert "http://127.0.0.1:8787" in capsys.readouterr().out
    assert (tmp_path / "data" / "billhound.db").is_file()


def test_main_on_a_host_listens_everywhere_on_the_platform_port(run_main, capsys):
    kw = run_main(BILLHOUND_HOST="0.0.0.0", PORT="10000")
    assert (kw["host"], kw["port"]) == ("0.0.0.0", 10000)
    out, err = capsys.readouterr()
    assert "http://127.0.0.1:10000" in out  # an address a browser can open
    assert "no login" not in err  # the demo is meant to be public


def test_main_warns_when_sandbox_mode_is_exposed(run_main, capsys):
    run_main(
        BILLHOUND_MODE="sandbox", PAYPAL_CLIENT_ID="x", PAYPAL_CLIENT_SECRET="y",
        BILLHOUND_HOST="0.0.0.0",
    )
    assert "no login" in capsys.readouterr().err


def test_main_rejects_a_bad_port_without_a_traceback(run_main, capsys):
    with pytest.raises(SystemExit) as exc:
        run_main(PORT="web")
    assert exc.value.code == 2
    assert "PORT='web'" in capsys.readouterr().err


@pytest.mark.parametrize("line", ["BILLHOUND_PORT=", 'BILLHOUND_PORT=""'])
def test_a_blank_port_in_dotenv_means_the_default(run_main, tmp_path, line):
    (tmp_path / ".env").write_text(f"{line}\n", encoding="utf-8")
    assert run_main()["port"] == 8787


def test_a_junk_port_in_dotenv_is_a_config_error(run_main, tmp_path, capsys):
    (tmp_path / ".env").write_text("BILLHOUND_PORT=abc\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        run_main()
    assert exc.value.code == 2
    assert "BILLHOUND_PORT='abc'" in capsys.readouterr().err


def test_banner_reaches_a_redirected_stdout_before_the_server_starts(run_main, monkeypatch):
    # Redirected to a file or pipe, stdout is block-buffered and uvicorn never flushes it.
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="utf-8"))
    run_main()  # the stubbed uvicorn.run returns at once, so nothing else flushed
    assert b"http://127.0.0.1:8787" in raw.getvalue()
    assert b"MCP endpoint: http://127.0.0.1:8787/mcp" in raw.getvalue()


# -------------------------------------------------------------- busy ports --
@pytest.fixture()
def busy_port():
    """A loopback port another server is listening on, with uvicorn's socket options."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        yield sock.getsockname()[1]


def test_a_port_in_use_is_detected(busy_port):
    assert REAL_BIND_ERROR("127.0.0.1", busy_port).errno == errno.EADDRINUSE


def test_a_free_port_passes_the_check():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert REAL_BIND_ERROR("127.0.0.1", port) is None


def test_main_explains_a_busy_port_instead_of_announcing_a_url(
    run_main, monkeypatch, capsys, busy_port
):
    monkeypatch.setattr(entry, "_bind_error", REAL_BIND_ERROR)
    with pytest.raises(SystemExit) as exc:
        run_main(BILLHOUND_PORT=str(busy_port))
    out, err = capsys.readouterr()
    assert exc.value.code == 2
    assert "http://" not in out  # no banner for a server that never started
    assert f"port {busy_port} is already in use" in err
    assert f"BILLHOUND_PORT={busy_port + 1}" in err


def test_main_explains_an_address_it_cannot_listen_on(run_main, monkeypatch, capsys):
    monkeypatch.setattr(entry, "_bind_error", REAL_BIND_ERROR)
    with pytest.raises(SystemExit) as exc:
        run_main(BILLHOUND_HOST="192.0.2.1")  # TEST-NET-1: never a local address
    assert exc.value.code == 2
    assert "cannot listen on 192.0.2.1:8787" in capsys.readouterr().err


# ------------------------------------------------------ sandbox key check --
def test_main_tries_the_sandbox_keys_once_before_serving(run_main, monkeypatch, capsys):
    fetched: list[str] = []

    def token(self, **kw):
        fetched.append("token")
        return "t"

    monkeypatch.setattr(SandboxPayPal, "_bearer_token", token)
    run_main(PAYPAL_CLIENT_ID="x", PAYPAL_CLIENT_SECRET="y")
    assert fetched == ["token"]
    assert "warning" not in capsys.readouterr().err


def test_main_warns_about_rejected_sandbox_keys_and_still_starts(run_main, monkeypatch, capsys):
    def rejected(self, **kw):
        raise PayPalError("Client Authentication failed", name="invalid_client", status_code=401)

    monkeypatch.setattr(SandboxPayPal, "_bearer_token", rejected)
    kw = run_main(PAYPAL_CLIENT_ID="x", PAYPAL_CLIENT_SECRET="wrong")
    assert kw["port"] == 8787  # never fatal: the server still starts
    err = capsys.readouterr().err
    assert "warning: PayPal sandbox check failed (invalid_client)" in err
    assert "Client Authentication failed" in err


def test_demo_mode_never_calls_paypal_at_startup(run_main, monkeypatch):
    monkeypatch.setattr(
        SandboxPayPal, "_bearer_token", lambda self, **kw: pytest.fail("demo mode called PayPal")
    )
    run_main()


def test_sandbox_key_check_reads_paypals_oauth_error():
    def oauth(request: httpx.Request) -> httpx.Response:
        body = {"error": "invalid_client", "error_description": "Client Authentication failed"}
        return httpx.Response(401, json=body)

    transport = httpx.MockTransport(oauth)
    gateway = SandboxPayPal("id", "secret", SANDBOX_API_BASE, transport=transport)
    problem = entry._sandbox_auth_problem(gateway)
    assert "(invalid_client): Client Authentication failed" in problem
    assert entry._sandbox_auth_problem(object()) is None  # only the real sandbox gateway


@pytest.mark.parametrize(
    "host, url",
    [
        ("127.0.0.1", "http://127.0.0.1:8787"),
        ("0.0.0.0", "http://127.0.0.1:8787"),
        ("::", "http://127.0.0.1:8787"),
        ("::1", "http://[::1]:8787"),
    ],
)
def test_banner_url_is_openable(host, url):
    assert entry._browser_url(host, 8787) == url


def test_shared_demo_status_checks_are_exempt_from_rate_limits(tmp_path):
    settings = load_settings({
        "BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "bh.db"), "BILLHOUND_SHARED_DEMO": "1",
    })
    assert settings.shared_demo and settings.is_demo
    with TestClient(create_app(settings)) as client:
        assert all(client.get("/api/status").status_code == 200 for _ in range(100))


# ------------------------------------------------------------ .env.example --
def _copy_env_example(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        (ROOT / ".env.example").read_text(encoding="utf-8"), encoding="utf-8"
    )


def test_a_copied_env_example_changes_nothing(clean_env, tmp_path):
    clean_env.chdir(tmp_path)
    _copy_env_example(tmp_path)
    load_dotenv()
    s = load_settings()
    assert (s.mode, s.host, s.port, s.ai_provider) == ("demo", "127.0.0.1", 8787, "deterministic")
    assert (s.db_path, s.paypal_api_base) == (Path("data/billhound.db"), SANDBOX_API_BASE)
    assert s.shared_demo is False  # a local copy is nobody else's demo
    assert s.injection_screen is True  # on whenever a key is added
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("BILLHOUND_HOST", "BILLHOUND_PORT", "BILLHOUND_DATA_DIR", "BILLHOUND_DB", "BILLHOUND_SHARED_DEMO",
                "BILLHOUND_INJECTION_SCREEN"):
        assert re.search(rf"^#?\s*{key}=", text, re.M), f".env.example does not list {key}"


def test_env_example_leaves_the_database_to_the_data_dir(clean_env, tmp_path):
    # BILLHOUND_DB beats BILLHOUND_DATA_DIR, so .env.example must not pin it.
    clean_env.chdir(tmp_path)
    _copy_env_example(tmp_path)
    clean_env.setenv("BILLHOUND_DATA_DIR", "/srv/billhound")
    load_dotenv()
    assert load_settings().db_path == Path("/srv/billhound/billhound.db")
