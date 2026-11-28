"""
Admin dashboard: request log, gaps, knowledge base and eval runs.

Server-rendered (Jinja2) under /dashboard. One admin account from .env:
DASHBOARD_USER plus DASHBOARD_PASSWORD_HASH (bcrypt; make one with
`python -m src.api.dashboard 'password'`). Login sets an HMAC-signed,
HttpOnly cookie signed with DASHBOARD_SECRET. Missing user or hash means
nobody can log in. NIM/NIP and session ids are masked unless ?show=1.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

import bcrypt
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from src.api import news, requestlog

load_dotenv()

USER = os.getenv("DASHBOARD_USER", "")
PASSWORD_HASH = os.getenv("DASHBOARD_PASSWORD_HASH", "")
# ponytail: random per process when unset, so a restart logs everyone out and
# several workers reject each other's cookies. Set DASHBOARD_SECRET in prod.
SECRET = os.getenv("DASHBOARD_SECRET") or secrets.token_hex(32)
SESSION_HOURS = 8
COOKIE = "agnes_dash"
FAQ_THRESHOLD = float(os.getenv("FAQ_THRESHOLD", "0.5"))
PAGE_SIZE = 50

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
router = APIRouter(prefix="/dashboard", include_in_schema=False)


# --- auth ---------------------------------------------------------------

def _sign(payload: str) -> str:
    return hmac.new(SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_cookie(user: str, now: Optional[float] = None) -> str:
    payload = f"{user}:{int((now or time.time()) + SESSION_HOURS * 3600)}"
    return f"{payload}:{_sign(payload)}"


def read_cookie(value: Optional[str], now: Optional[float] = None) -> Optional[str]:
    """The user name in a valid, unexpired cookie, else None."""
    try:
        user, exp, sig = (value or "").rsplit(":", 2)
    except ValueError:
        return None
    ok = hmac.compare_digest(sig, _sign(f"{user}:{exp}"))
    return user if ok and exp.isdigit() and int(exp) > (now or time.time()) and user == USER else None


def check_password(user: str, password: str) -> bool:
    if not (USER and PASSWORD_HASH):
        return False
    try:
        ok = bcrypt.checkpw(password.encode(), PASSWORD_HASH.encode())
    except ValueError:  # malformed hash in .env
        return False
    return ok and hmac.compare_digest(user.encode(), USER.encode())


def require_login(request: Request) -> str:
    user = read_cookie(request.cookies.get(COOKIE))
    if not user:
        raise HTTPException(303, headers={"Location": "/dashboard/login"})
    return user


@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request):
    return templates.TemplateResponse(request, "login.html", {"error": None})


@router.post("/login")
def login(request: Request, username: str = Form(""), password: str = Form("")):
    # ponytail: no lockout; bcrypt's ~0.2s per try is the only brake. Put the
    # dashboard behind the VPN or a proxy rate limit if it's ever public.
    if not check_password(username, password):
        return templates.TemplateResponse(
            request, "login.html", {"error": "Wrong username or password"}, status_code=401
        )
    resp = RedirectResponse("/dashboard", status_code=303)
    resp.set_cookie(
        COOKIE, make_cookie(username), max_age=SESSION_HOURS * 3600, httponly=True,
        samesite="strict", secure=request.url.scheme == "https", path="/dashboard",
    )
    return resp


@router.post("/logout")
def logout():
    resp = RedirectResponse("/dashboard/login", status_code=303)
    resp.delete_cookie(COOKIE, path="/dashboard")
    return resp


# --- data ---------------------------------------------------------------

def mask(value: Optional[str], show: bool = False) -> str:
    if not value or show:
        return value or ""
    return value[:2] + "*" * max(len(value) - 4, 2) + value[-2:] if len(value) > 4 else "****"


def _db() -> sqlite3.Connection:
    return requestlog.connect()


def _since(**delta) -> str:
    return (datetime.now(timezone.utc) - timedelta(**delta)).isoformat(timespec="seconds")


def _row(r: sqlite3.Row, show: bool) -> dict:
    d = dict(r)
    user = json.loads(d["user"]) if d.get("user") else {}
    if "id" in user:
        user["id"] = mask(str(user["id"]), show)
    d["user"] = user
    d["session_id"] = mask(d.get("session_id"), show)
    d["sources"] = json.loads(d["sources"]) if d.get("sources") else []
    return d


def stats(days: int = 7) -> dict:
    with closing(_db()) as c:
        since = _since(days=days)
        s = dict(c.execute(
            "SELECT COUNT(*) total, SUM(lane='faq') faq, SUM(answered=0) unanswered,"
            " SUM(error IS NOT NULL) errors FROM requests WHERE ts >= ?", (since,)
        ).fetchone())
        s["all_time"] = c.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        s["last_24h"] = c.execute("SELECT COUNT(*) FROM requests WHERE ts >= ?", (_since(hours=24),)).fetchone()[0]
        lat = [r[0] for r in c.execute(
            "SELECT latency_ms FROM requests WHERE ts >= ? AND latency_ms IS NOT NULL ORDER BY latency_ms", (since,)
        )]
        s["daily"] = [dict(r) for r in c.execute(
            "SELECT substr(ts,1,10) day, COUNT(*) n, SUM(lane='faq') faq, SUM(answered=0) unanswered"
            " FROM requests WHERE ts >= ? GROUP BY day ORDER BY day DESC", (_since(days=14),)
        )]
    n = s["total"] or 0
    pct = lambda k: round(100 * (s[k] or 0) / n, 1) if n else 0.0
    s.update(days=days, faq_pct=pct("faq"), unanswered_pct=pct("unanswered"), error_pct=pct("errors"))
    s["p50"] = lat[len(lat) // 2] if lat else None
    s["p95"] = lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else None
    return s


def search_requests(q: str = "", lane: str = "", only: str = "", page: int = 1, show: bool = False) -> tuple[list, int]:
    where, args = [], []
    if q:
        where.append("(question LIKE ? OR answer LIKE ?)")
        args += [f"%{q}%"] * 2
    if lane:
        where.append("lane = ?")
        args.append(lane)
    if only == "unanswered":
        where.append("answered = 0")
    elif only == "errors":
        where.append("error IS NOT NULL")
    sql = " WHERE " + " AND ".join(where) if where else ""
    with closing(_db()) as c:
        total = c.execute(f"SELECT COUNT(*) FROM requests{sql}", args).fetchone()[0]
        rows = c.execute(
            f"SELECT * FROM requests{sql} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*args, PAGE_SIZE, (max(page, 1) - 1) * PAGE_SIZE],
        ).fetchall()
    return [_row(r, show) for r in rows], total


def gaps(days: int = 30) -> list[dict]:
    """Questions Agnes couldn't answer or answered on weak retrieval, most asked first."""
    with closing(_db()) as c:
        return [dict(r) for r in c.execute(
            "SELECT lower(trim(question)) q, COUNT(*) n, MAX(ts) last, MAX(top_score) best,"
            " SUM(answered=0) unanswered, SUM(error IS NOT NULL) errors FROM requests"
            " WHERE ts >= ? AND lane != 'faq' AND (answered = 0 OR error IS NOT NULL OR top_score < ?)"
            " GROUP BY q ORDER BY n DESC, last DESC LIMIT 200",
            (_since(days=days), FAQ_THRESHOLD),
        )]


def knowledge() -> dict:
    from src.retrieval.faq import load_entries

    faq_dir = Path(os.getenv("FAQ_DIR", "documents/faq"))
    entries = load_entries(os.getenv("FAQ_SOURCES", "documents/unnes/*.txt"), faq_dir / "paraphrases.json")
    by_source: dict[str, int] = {}
    for e in entries:
        by_source[e.source] = by_source.get(e.source, 0) + 1
    docs = sorted(
        (str(p.relative_to("documents")), p.stat().st_size)
        for p in Path("documents").rglob("*") if p.is_file()
    )
    return {
        "faq_total": len(entries),
        "faq_by_source": sorted(by_source.items()),
        "with_paraphrases": sum(1 for e in entries if e.variants),
        "entries": entries,
        "docs": docs,
    }


def eval_runs() -> list[dict]:
    runs = []
    for p in sorted(Path("eval/runs").glob("*.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        runs.append({"name": p.name, "data": data})
    return runs


# --- pages --------------------------------------------------------------

def _page(request: Request, name: str, **ctx):
    return templates.TemplateResponse(request, name, {"page": name.split(".")[0], **ctx})


@router.get("", response_class=HTMLResponse)
def overview(request: Request, days: int = 7, _: str = Depends(require_login)):
    return _page(request, "overview.html", s=stats(max(1, min(days, 365))))


@router.get("/requests", response_class=HTMLResponse)
def requests_page(request: Request, q: str = "", lane: str = "", only: str = "", page: int = 1,
                  show: bool = False, _: str = Depends(require_login)):
    rows, total = search_requests(q, lane, only, page, show)
    return _page(request, "requests.html", rows=rows, total=total, q=q, lane=lane, only=only,
                 p=max(page, 1), pages=max(1, -(-total // PAGE_SIZE)), show=show)


@router.get("/gaps", response_class=HTMLResponse)
def gaps_page(request: Request, days: int = 30, _: str = Depends(require_login)):
    return _page(request, "gaps.html", rows=gaps(max(1, min(days, 365))), days=days, threshold=FAQ_THRESHOLD)


@router.get("/knowledge", response_class=HTMLResponse)
def knowledge_page(request: Request, _: str = Depends(require_login)):
    return _page(request, "knowledge.html", k=knowledge())


@router.get("/eval", response_class=HTMLResponse)
def eval_page(request: Request, _: str = Depends(require_login)):
    return _page(request, "eval.html", runs=eval_runs())


# ponytail: these POSTs rely on the SameSite=Strict cookie for CSRF; add a
# form token if the dashboard is ever served from a shared origin.
@router.get("/news", response_class=HTMLResponse)
def news_page(request: Request, status: str = "pending", msg: str = "", _: str = Depends(require_login)):
    status = status if status in {"pending", "ingested", "rejected"} else "pending"
    return _page(request, "news.html", rows=news.listing(status), counts=news.counts(),
                 status=status, msg=msg, feeds=news.FEEDS)


@router.post("/news/fetch")
async def news_fetch(_: str = Depends(require_login)):
    n = await news.collect()
    return RedirectResponse(f"/dashboard/news?msg={n}+new+item(s)", status_code=303)


@router.post("/news/{news_id}/approve")
async def news_approve(news_id: int, user: str = Depends(require_login)):
    error = await news.approve(news_id, user)
    msg = f"Ingest failed: {error}" if error else "Ingested"
    return RedirectResponse(f"/dashboard/news?msg={quote_plus(msg)}", status_code=303)


@router.post("/news/{news_id}/reject")
def news_reject(news_id: int, user: str = Depends(require_login)):
    news.reject(news_id, user)
    return RedirectResponse("/dashboard/news?msg=Rejected", status_code=303)


if __name__ == "__main__":  # python -m src.api.dashboard 'password' -> DASHBOARD_PASSWORD_HASH
    import sys

    print(bcrypt.hashpw(sys.argv[1].encode(), bcrypt.gensalt()).decode())
