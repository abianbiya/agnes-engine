"""Dashboard: login cookie, masking, auth gate and every page rendering."""

import bcrypt
import pytest
from fastapi.testclient import TestClient

from src.api import dashboard, requestlog


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(dashboard, "USER", "admin")
    monkeypatch.setattr(dashboard, "PASSWORD_HASH", bcrypt.hashpw(b"pw", bcrypt.gensalt(4)).decode())
    from src.api.app import app

    return TestClient(app)  # no context manager: skip lifespan warmup


def login(client):
    r = client.post("/dashboard/login", data={"username": "admin", "password": "pw"}, follow_redirects=False)
    assert r.status_code == 303
    return r


def test_cookie_roundtrip_tamper_expiry(monkeypatch):
    monkeypatch.setattr(dashboard, "USER", "admin")
    c = dashboard.make_cookie("admin", now=1000)
    assert dashboard.read_cookie(c, now=1001) == "admin"
    assert dashboard.read_cookie(c, now=1000 + 9 * 3600) is None  # expired
    assert dashboard.read_cookie(c.replace("admin", "admim"), now=1001) is None
    assert dashboard.read_cookie(c[:-1] + ("0" if c[-1] != "0" else "1"), now=1001) is None
    assert dashboard.read_cookie(None) is None and dashboard.read_cookie("junk") is None


def test_mask():
    assert dashboard.mask("4611420001") == "46******01"
    assert dashboard.mask("4611420001", show=True) == "4611420001"
    assert dashboard.mask("abc") == "****" and dashboard.mask(None) == ""


def test_unset_credentials_lock_login(monkeypatch):
    monkeypatch.setattr(dashboard, "USER", "")
    monkeypatch.setattr(dashboard, "PASSWORD_HASH", "")
    assert not dashboard.check_password("", "")


def test_pages_need_login(client):
    for path in ["", "/requests", "/gaps", "/knowledge", "/eval"]:
        r = client.get("/dashboard" + path, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/dashboard/login"
    r = client.post("/dashboard/login", data={"username": "admin", "password": "no"})
    assert r.status_code == 401


def test_pages_render_and_mask(client):
    requestlog.record("berapa ukt?", "Rp 1 juta", user={"id": "4611420001", "role": "mahasiswa"},
                      session_id="sess-123456", latency_ms=120)
    requestlog.record("siapa rektor 2099?", requestlog.NO_ANSWER, latency_ms=300)
    login(client)
    for path in ["", "/requests", "/gaps", "/knowledge", "/eval"]:
        assert client.get("/dashboard" + path).status_code == 200, path
    page = client.get("/dashboard/requests").text
    assert "berapa ukt?" in page and "4611420001" not in page and "46******01" in page
    assert "4611420001" in client.get("/dashboard/requests?show=1").text
    assert "siapa rektor 2099?" in client.get("/dashboard/gaps").text
    assert "<b>2</b>requests" in client.get("/dashboard").text
    client.post("/dashboard/logout")
    assert client.get("/dashboard", follow_redirects=False).status_code == 303
