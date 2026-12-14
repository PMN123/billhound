"""Host allow-list (DNS rebinding) and same-origin writes (CSRF).

A page on another site can make the browser POST to 127.0.0.1:8787, and a
rebinding page can even read the answers. Neither may act on the book; the
hosted demo (Render) and local curl/tests must keep working.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from billhound.api import allowed_hosts, configured_hosts, create_app
from billhound.config import load_settings

EVIL = "https://evil.example"


@pytest.fixture()
def make_client(tmp_path, monkeypatch):
    monkeypatch.delenv("BILLHOUND_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("RENDER_EXTERNAL_HOSTNAME", raising=False)
    clients = []

    def _make(env: dict | None = None, **settings_env) -> TestClient:
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        settings = load_settings(
            {"BILLHOUND_MODE": "demo", "BILLHOUND_DB": str(tmp_path / "guard.db"), **settings_env}
        )
        c = TestClient(create_app(settings))
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.close()


def _first_reminder(client) -> dict:
    return client.get("/api/chase/queue").json()["queue"][0]["reminder"]


def test_cross_site_writes_are_refused_with_no_side_effect(make_client):
    c = make_client()
    rem = _first_reminder(c)  # the seeded final notice for MOCK-1009
    store = c.app.state.billhound.store

    # An auto-submitted <form method=POST> or a no-cors fetch from another site.
    r = c.post(f"/api/chase/{rem['id']}/approve", headers={"Origin": EVIL})
    assert r.status_code == 403
    assert r.json()["error"] == "CROSS_SITE_REQUEST"
    assert store.get_reminder(rem["id"]).status == "pending"  # the human gate held

    assert c.post("/api/invoices/MOCK-1008/cancel", headers={"Origin": EVIL}).status_code == 403
    assert c.post("/api/demo/advance", json={"days": 7}, headers={"Origin": EVIL}).status_code == 403
    assert c.delete("/api/invoices/MOCK-1003", headers={"Origin": EVIL}).status_code == 403
    # Sandboxed iframes and file:// pages send Origin: null.
    assert c.post("/api/demo/reset", headers={"Origin": "null"}).status_code == 403
    # No Origin, but the browser says another site sent it.
    assert c.post("/api/chase/run", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403

    status = c.get("/api/status").json()
    assert status["clock_offset_days"] == 0
    invoices = {i["id"]: i["status"] for i in c.get("/api/invoices").json()["invoices"]}
    assert invoices["MOCK-1008"] == "SENT"
    assert "MOCK-1003" in invoices


def test_same_origin_and_originless_writes_pass(make_client):
    c = make_client()
    # The UI's own fetches (relative URLs) carry its origin.
    ok = c.post("/api/settings", json={"tone": "firm"}, headers={"Origin": "http://testserver"})
    assert ok.status_code == 200
    local = {"Host": "127.0.0.1:8787", "Origin": "http://127.0.0.1:8787", "Sec-Fetch-Site": "same-origin"}
    assert c.post("/api/settings", json={"tone": "friendly"}, headers=local).status_code == 200
    # curl, scripts and tests send no Origin at all.
    assert c.post("/api/settings", json={"tone": "neutral"}).status_code == 200
    # Another app on another local port is a different origin.
    other_port = {"Host": "localhost:8787", "Origin": "http://localhost:3000"}
    assert c.post("/api/settings", json={"tone": "firm"}, headers=other_port).status_code == 403
    assert c.get("/api/status").json()["tone"] == "neutral"


def test_unknown_host_is_refused_except_for_health_checks(make_client):
    c = make_client()
    rebound = {"Host": "evil.example:8787"}
    for path in ("/api/invoices", "/api/clients", "/api/events", "/"):
        r = c.get(path, headers=rebound)
        assert r.status_code == 400, path
        assert r.json()["error"] == "INVALID_HOST"
    # A rebinding page is same-origin with itself, so Origin == Host passes the
    # CSRF check; the Host allow-list is what stops it.
    hit = c.post("/api/demo/reset", headers={**rebound, "Origin": "http://evil.example:8787"})
    assert hit.status_code == 400
    # Health checkers may call the server by any name (Render, Docker).
    assert c.get("/api/status", headers={"Host": "10.0.4.12:10000"}).status_code == 200


@pytest.mark.parametrize("host", ["127.0.0.1:8787", "localhost:8787", "[::1]:8787", "LOCALHOST", "localhost."])
def test_loopback_names_are_served(make_client, host):
    assert make_client().get("/api/invoices", headers={"Host": host}).status_code == 200


def test_render_hostname_works_with_no_configuration(make_client):
    c = make_client(env={"RENDER_EXTERNAL_HOSTNAME": "billhound.onrender.com"})
    public = {"Host": "billhound.onrender.com"}
    assert c.get("/api/invoices", headers=public).status_code == 200
    write = c.post(
        "/api/settings",
        json={"autopilot": True},
        headers={**public, "Origin": "https://billhound.onrender.com"},
    )
    assert write.status_code == 200
    assert c.get("/api/invoices", headers={"Host": "other.onrender.com"}).status_code == 400


def test_configured_public_host_and_proxy_rewritten_host(make_client):
    c = make_client(env={"BILLHOUND_ALLOWED_HOSTS": "billing.example.com"})
    assert c.get("/api/invoices", headers={"Host": "billing.example.com"}).status_code == 200
    # A proxy that rewrites Host to the upstream address: the configured
    # public origin is still trusted for writes.
    behind_proxy = {"Host": "127.0.0.1:8787", "Origin": "https://billing.example.com"}
    assert c.post("/api/settings", json={"tone": "firm"}, headers=behind_proxy).status_code == 200


def test_wildcard_allows_any_host_but_still_blocks_cross_site_writes(make_client):
    c = make_client(env={"BILLHOUND_ALLOWED_HOSTS": "*"})
    assert c.get("/api/invoices", headers={"Host": "anything.example"}).status_code == 200
    same = {"Host": "anything.example", "Origin": "http://anything.example"}
    assert c.post("/api/settings", json={"tone": "firm"}, headers=same).status_code == 200
    cross = {"Host": "anything.example", "Origin": EVIL}
    assert c.post("/api/settings", json={"tone": "firm"}, headers=cross).status_code == 403


def test_host_configuration_parsing(tmp_path):
    env = {
        "BILLHOUND_ALLOWED_HOSTS": " Billing.Example.com, https://demo.example.org:8443 ,,app.test:9000 ",
        "RENDER_EXTERNAL_HOSTNAME": "billhound.onrender.com",
    }
    public = configured_hosts(env)
    assert public == {"billing.example.com", "demo.example.org", "app.test", "billhound.onrender.com"}
    assert configured_hosts({}) == frozenset()
    assert "*" in configured_hosts({"BILLHOUND_ALLOWED_HOSTS": "*"})

    def settings(host: str):
        return load_settings({"BILLHOUND_HOST": host, "BILLHOUND_DB": str(tmp_path / "x.db")})

    # A specific bind address is a name the server answers to; wildcards are not.
    assert "192.168.1.20" in allowed_hosts(settings("192.168.1.20"), frozenset())
    assert allowed_hosts(settings("0.0.0.0"), frozenset()) == {"localhost", "127.0.0.1", "::1", "testserver"}
    assert allowed_hosts(settings("::"), public) >= public
    assert allowed_hosts(settings("127.0.0.1"), frozenset({"*"})) is None
