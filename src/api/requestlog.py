"""
Request log: one SQLite row per chat request.

Feeds the dashboard (requests, gaps, stats) and is where new golden-set
questions come from. A daily task started in the app lifespan writes every
finished month to REQUEST_LOG_ARCHIVE_DIR/requests-YYYY-MM.jsonl.gz (kept for
offline analysis), then purges rows older than REQUEST_LOG_RETENTION_DAYS.
A row is only purged once its month is archived.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from dotenv import load_dotenv

from src.chat.prompts import NO_ANSWER
from src.utils.logging import get_logger

logger = get_logger(__name__)

load_dotenv()

# ponytail: plain env vars like notify.py. Swap SQLite for Postgres if the
# dashboard ever needs more than one API replica writing to the same log.
DB_PATH = os.getenv("REQUEST_LOG_PATH", "data/requests.db")
RETENTION_DAYS = int(os.getenv("REQUEST_LOG_RETENTION_DAYS", "365"))
# Default: an "archive" folder next to the database.
ARCHIVE_DIR = os.getenv("REQUEST_LOG_ARCHIVE_DIR", "")
_JSON_COLUMNS = ("user", "sources", "tool_calls")

# The model echoes NO_ANSWER but may trim the tail; its opening is stable.
_NO_ANSWER_HEAD = NO_ANSWER[:40]

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id          INTEGER PRIMARY KEY,
    ts          TEXT NOT NULL,      -- UTC ISO-8601
    session_id  TEXT,
    user        TEXT,               -- JSON profile sent by the client
    question    TEXT NOT NULL,
    answer      TEXT,
    answered    INTEGER,            -- 0 when Agnes said it has no information
    lane        TEXT,               -- rag | faq | news | mcp
    method      TEXT,               -- retrieval method
    top_score   REAL,
    sources     TEXT,               -- JSON list
    tool_calls  TEXT,               -- JSON list
    latency_ms  INTEGER,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS requests_ts ON requests(ts);
"""


def connect(path: Optional[str] = None) -> sqlite3.Connection:
    """Open the log, creating the file and table on first use."""
    path = path or DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def is_answered(answer: Optional[str]) -> bool:
    return bool(answer) and _NO_ANSWER_HEAD not in answer


def record(
    question: str,
    answer: Optional[str] = None,
    *,
    session_id: Optional[str] = None,
    user: Optional[dict] = None,
    lane: Optional[str] = None,
    method: Optional[str] = None,
    sources: Iterable[Any] = (),
    tool_calls: Optional[list] = None,
    latency_ms: Optional[int] = None,
    error: Optional[str] = None,
    path: Optional[str] = None,
) -> int:
    """Insert one row. sources are chain SourceDocuments (anything with to_dict)."""
    sources = [s.to_dict() if hasattr(s, "to_dict") else s for s in sources]
    scores = [s.get("relevance_score") for s in sources if s.get("relevance_score") is not None]
    if lane is None:
        lane = "faq" if any(s.get("retrieval_method") == "faq" for s in sources) else "rag"
    row = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        session_id,
        json.dumps(user, ensure_ascii=False) if user else None,
        question,
        answer,
        None if error else int(is_answered(answer)),
        lane,
        method,
        max(scores) if scores else None,
        json.dumps(sources, ensure_ascii=False),
        json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None,
        latency_ms,
        error,
    )
    with closing(connect(path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO requests (ts, session_id, user, question, answer, answered, lane,"
            " method, top_score, sources, tool_calls, latency_ms, error)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            row,
        )
        return cur.lastrowid


async def log(question: str, answer: Optional[str], started: float, **fields: Any) -> None:
    """Record a request off the event loop. Never raises: logging must not break chat."""
    fields.setdefault("latency_ms", int((time.perf_counter() - started) * 1000))
    try:
        await asyncio.to_thread(record, question, answer, **fields)
    except Exception as e:
        logger.warning("request_log_failed", error=str(e))


def _archive_dir(path: Optional[str] = None) -> Path:
    return Path(ARCHIVE_DIR) if ARCHIVE_DIR else Path(path or DB_PATH).parent / "archive"


def archive_month(month: str, path: Optional[str] = None) -> Path:
    """Write every row of month (YYYY-MM) to a gzipped JSONL file and return it.

    JSON columns come out as objects, so the file reads straight into
    pandas.read_json(..., lines=True) or DuckDB.
    """
    out = _archive_dir(path) / f"requests-{month}.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")  # a crash never leaves a half file
    with closing(connect(path)) as conn, gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in conn.execute("SELECT * FROM requests WHERE substr(ts, 1, 7) = ? ORDER BY id", (month,)):
            row = dict(r)
            for k in _JSON_COLUMNS:
                row[k] = json.loads(row[k]) if row[k] else None
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)
    return out


def archive_closed_months(path: Optional[str] = None) -> list[Path]:
    """Archive each finished month that has rows and no archive file yet."""
    this_month = datetime.now(timezone.utc).strftime("%Y-%m")
    with closing(connect(path)) as conn:
        months = [r[0] for r in conn.execute(
            "SELECT DISTINCT substr(ts, 1, 7) FROM requests WHERE substr(ts, 1, 7) < ? ORDER BY 1",
            (this_month,),
        )]
    done = _archive_dir(path)
    return [archive_month(m, path) for m in months if not (done / f"requests-{m}.jsonl.gz").exists()]


def purge(days: int = RETENTION_DAYS, path: Optional[str] = None) -> int:
    """Delete rows older than days, after archiving their months. Returns how many went."""
    archive_closed_months(path)  # rows past retention are always in a finished month
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with closing(connect(path)) as conn, conn:
        return conn.execute("DELETE FROM requests WHERE ts < ?", (cutoff,)).rowcount


async def watch_retention() -> None:
    """Archive finished months and purge expired rows, at startup and then daily."""
    while True:
        try:
            removed = await asyncio.to_thread(purge)
            if removed:
                logger.info("request_log_purged", removed=removed)
        except Exception as e:
            logger.warning("request_log_purge_failed", error=str(e))
        await asyncio.sleep(24 * 3600)


if __name__ == "__main__":  # python -m src.api.requestlog 2026-11  -> re-archive one month now
    import sys

    print(archive_month(sys.argv[1]) if len(sys.argv) > 1 else archive_closed_months())
