"""
Service authentication.

Only the MyUNNES client backend may call the chat API; it sends
`X-API-Key: $SERVICE_API_KEY`. Ingest, document listing and collection
deletion need `X-API-Key: $ADMIN_API_KEY` (the admin key also works on the
chat routes). A key left unset locks its routes with 401: missing config
must never mean an open API.

The client also asserts who the user is (step 3), so anyone holding the
service key can act as any user. The key belongs on the client's server,
never in browser JavaScript.
"""

from __future__ import annotations

import hmac
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import Header, HTTPException, status

load_dotenv()

SERVICE_API_KEY = os.getenv("SERVICE_API_KEY", "")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")

# Only tests set this (tests/conftest.py); nothing reads it from the environment.
AUTH_DISABLED = False


def _matches(given: Optional[str], expected: str) -> bool:
    return bool(expected and given) and hmac.compare_digest(given.encode(), expected.encode())


def _deny() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key",
        headers={"WWW-Authenticate": "ApiKey"},
    )


def require_service(x_api_key: Optional[str] = Header(None)) -> None:
    """Chat, search and session routes: the client backend (or an admin)."""
    if AUTH_DISABLED or _matches(x_api_key, SERVICE_API_KEY) or _matches(x_api_key, ADMIN_API_KEY):
        return
    raise _deny()


def require_admin(x_api_key: Optional[str] = Header(None)) -> None:
    """Routes that change or list the knowledge base."""
    if AUTH_DISABLED or _matches(x_api_key, ADMIN_API_KEY):
        return
    raise _deny()
