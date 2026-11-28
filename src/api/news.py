"""
News lane: RSS items wait in a queue until an operator approves them.

watch_feeds() polls NEWS_FEEDS every NEWS_POLL_MINUTES and stores new items
as 'pending' (dedup on URL and on body hash). Nothing reaches the knowledge
base until someone presses Approve on /dashboard/news; then the article is
ingested as markdown with frontmatter (title, url, published_at), so its
chunks carry the source link and date. Reject keeps the row so the item is
never queued again.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Optional

import httpx
import yaml
from bs4 import BeautifulSoup

from src.api import requestlog
from src.utils.logging import get_logger

logger = get_logger(__name__)

FEEDS = [f.strip() for f in os.getenv(
    "NEWS_FEEDS", "https://unnes.ac.id/feed/,https://unnes.ac.id/admission/feed/"
).split(",") if f.strip()]
POLL_MINUTES = int(os.getenv("NEWS_POLL_MINUTES", "30"))
_CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"

SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id           INTEGER PRIMARY KEY,
    url          TEXT NOT NULL UNIQUE,
    feed         TEXT,
    title        TEXT NOT NULL,
    category     TEXT,
    published_at TEXT,              -- UTC ISO-8601
    body         TEXT NOT NULL,     -- plain text
    hash         TEXT NOT NULL,     -- sha256 of body
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending | ingested | rejected
    fetched_at   TEXT NOT NULL,
    decided_at   TEXT,
    decided_by   TEXT,
    error        TEXT
);
CREATE INDEX IF NOT EXISTS news_status ON news(status, published_at);
"""


def connect(path: Optional[str] = None) -> sqlite3.Connection:
    conn = requestlog.connect(path)  # same file as the request log
    conn.executescript(SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_BLOCKS = ["p", "br", "li", "div", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "blockquote"]


def _text(html: str) -> str:
    """HTML to plain text: one line per block element, inline tags kept inline."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_BLOCKS):
        tag.append("\n")
    lines = (" ".join(line.split()) for line in soup.get_text().splitlines())
    return "\n".join(line for line in lines if line)


def parse_feed(xml: str | bytes, feed: str = "") -> list[dict]:
    """RSS 2.0 items (WordPress style, full text in content:encoded) as dicts."""
    items = []
    for it in ET.fromstring(xml).iter("item"):
        url = (it.findtext("link") or "").strip()
        title = (it.findtext("title") or "").strip()
        html = it.findtext(_CONTENT) or it.findtext("description") or ""
        body = _text(html)
        if not (url.startswith(("https://", "http://")) and title and body):
            continue
        try:
            published = parsedate_to_datetime(it.findtext("pubDate") or "").astimezone(timezone.utc)
            published_at = published.isoformat(timespec="seconds")
        except (TypeError, ValueError):
            published_at = None
        items.append({
            "url": url, "feed": feed, "title": title, "category": it.findtext("category"),
            "published_at": published_at, "body": body,
            "hash": hashlib.sha256(body.encode()).hexdigest(),
        })
    return items


def queue(items: list[dict], path: Optional[str] = None) -> int:
    """Store unseen items as pending. Returns how many were new."""
    new = 0
    with closing(connect(path)) as c, c:
        for i in items:
            if c.execute("SELECT 1 FROM news WHERE url = ? OR hash = ?", (i["url"], i["hash"])).fetchone():
                continue
            c.execute(
                "INSERT INTO news (url, feed, title, category, published_at, body, hash, fetched_at)"
                " VALUES (:url, :feed, :title, :category, :published_at, :body, :hash, :fetched_at)",
                {**i, "fetched_at": _now()},
            )
            new += 1
    return new


async def collect(feeds: Optional[list[str]] = None) -> int:
    """Fetch every feed and queue new items. One broken feed doesn't stop the rest."""
    new = 0
    async with httpx.AsyncClient(timeout=30, follow_redirects=True,
                                 headers={"User-Agent": "agnes-engine"}) as http:
        for feed in feeds or FEEDS:
            try:
                r = await http.get(feed)
                r.raise_for_status()
                new += await asyncio.to_thread(queue, parse_feed(r.content, feed))
            except Exception as e:
                logger.warning("news_feed_failed", feed=feed, error=str(e))
    if new:
        logger.info("news_queued", new=new)
    return new


async def watch_feeds() -> None:
    while True:
        await collect()
        await asyncio.sleep(POLL_MINUTES * 60)


def listing(status: str = "pending", path: Optional[str] = None) -> list[dict]:
    with closing(connect(path)) as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM news WHERE status = ? ORDER BY published_at DESC, id DESC LIMIT 200", (status,)
        )]


def counts(path: Optional[str] = None) -> dict:
    with closing(connect(path)) as c:
        return dict(c.execute("SELECT status, COUNT(*) FROM news GROUP BY status").fetchall())


def to_markdown(item: dict) -> str:
    fm = {"document_type": "Berita UNNES", "title": item["title"], "url": item["url"],
          "published_at": item["published_at"], "category": item["category"]}
    date = (item["published_at"] or "")[:10]
    head = yaml.safe_dump({k: v for k, v in fm.items() if v}, allow_unicode=True, sort_keys=False)
    return f"---\n{head}---\n# {item['title']}\n\nTanggal terbit: {date}\nSumber: {item['url']}\n\n{item['body']}\n"


def _decide(news_id: int, status: str, user: str, error: Optional[str] = None, path: Optional[str] = None) -> None:
    with closing(connect(path)) as c, c:
        c.execute("UPDATE news SET status = ?, decided_at = ?, decided_by = ?, error = ? WHERE id = ?",
                  (status, _now(), user, error, news_id))


def reject(news_id: int, user: str, path: Optional[str] = None) -> None:
    _decide(news_id, "rejected", user, path=path)


def _pipeline():
    from src.api.dependencies import get_ingestion_pipeline, get_settings, get_vectorstore

    return get_ingestion_pipeline(get_settings(), get_vectorstore(get_settings()))


async def approve(news_id: int, user: str, pipeline=None, path: Optional[str] = None) -> Optional[str]:
    """Ingest one pending item. Returns an error message, or None on success."""
    with closing(connect(path)) as c:
        row = c.execute("SELECT * FROM news WHERE id = ? AND status = 'pending'", (news_id,)).fetchone()
    if not row:
        return "Not found or already decided"
    item = dict(row)
    pipeline = pipeline or _pipeline()
    slug = re.sub(r"[^a-z0-9]+", "-", item["url"].lower().rstrip("/").rsplit("/", 1)[-1])[:80].strip("-")
    workdir = Path(tempfile.mkdtemp())
    try:
        file = workdir / f"news-{slug or news_id}.md"  # same name = replaced on re-ingest
        file.write_text(to_markdown(item), encoding="utf-8")
        result = await pipeline.ingest_file(file)
        error = None if result.success else (result.error or "ingest failed")
    except Exception as e:
        error = str(e)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        from src.api.dependencies import invalidate_retriever_caches

        invalidate_retriever_caches()
    if error:  # stays pending so it can be retried
        with closing(connect(path)) as c, c:
            c.execute("UPDATE news SET error = ? WHERE id = ?", (error, news_id))
    else:
        _decide(news_id, "ingested", user, path=path)
    logger.info("news_decided", id=news_id, user=user, error=error)
    return error
