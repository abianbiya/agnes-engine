"""API keys: the chat routes need the service key, KB-changing routes the admin key.

Route-level tests only assert rejections (401 is raised before any handler
runs). Acceptance is checked on the dependencies themselves, so no test ever
reaches a real ingest or collection delete.
"""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api import security
from src.api.app import create_app

SERVICE, ADMIN = "svc-key", "adm-key"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setattr(security, "AUTH_DISABLED", False)
    monkeypatch.setattr(security, "SERVICE_API_KEY", SERVICE)
    monkeypatch.setattr(security, "ADMIN_API_KEY", ADMIN)


@pytest.fixture
def client():
    return TestClient(create_app(), raise_server_exceptions=False)


SERVICE_ROUTES = [
    ("post", "/api/v1/chat"),
    ("post", "/api/v1/chat/stream"),
    ("post", "/api/v1/search"),
    ("delete", "/api/v1/session/abc"),
]
ADMIN_ROUTES = [
    ("post", "/api/v1/ingest"),
    ("post", "/api/v1/ingest/text"),
    ("post", "/api/v1/ingest/batch"),
    ("get", "/api/v1/documents"),
    ("delete", "/api/v1/collection"),
]


def call(client, method, path, key=None):
    headers = {"X-API-Key": key} if key is not None else {}
    return getattr(client, method)(path, headers=headers)


@pytest.mark.parametrize("method,path", SERVICE_ROUTES + ADMIN_ROUTES)
@pytest.mark.parametrize("key", [None, "", "wrong"])
def test_missing_or_wrong_key_is_401(client, method, path, key):
    assert call(client, method, path, key).status_code == 401


@pytest.mark.parametrize("method,path", ADMIN_ROUTES)
def test_service_key_cannot_touch_the_knowledge_base(client, method, path):
    assert call(client, method, path, SERVICE).status_code == 401


def rejects(dependency, key):
    try:
        dependency(key)
    except HTTPException as e:
        return e.status_code == 401
    return False


@pytest.mark.parametrize("key,ok", [(SERVICE, True), (ADMIN, True), ("wrong", False), (None, False)])
def test_require_service(key, ok):
    assert rejects(security.require_service, key) is not ok


@pytest.mark.parametrize("key,ok", [(ADMIN, True), (SERVICE, False), ("wrong", False), (None, False)])
def test_require_admin(key, ok):
    assert rejects(security.require_admin, key) is not ok


def test_unset_keys_lock_everything(monkeypatch):
    monkeypatch.setattr(security, "SERVICE_API_KEY", "")
    monkeypatch.setattr(security, "ADMIN_API_KEY", "")
    assert rejects(security.require_service, "")
    assert rejects(security.require_admin, "")


def test_health_and_root_stay_public(client):
    assert client.get("/").status_code == 200
    assert call(client, "get", "/api/v1/health").status_code != 401
