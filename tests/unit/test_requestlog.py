"""Request log: rows land, answered flag is right, retention purges, routes log."""

import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from src.api import requestlog
from src.api.app import create_app
from src.chat.chain import SourceDocument
from src.chat.prompts import NO_ANSWER


def rows():
    with requestlog.connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM requests ORDER BY id")]


def test_record_stores_row_with_top_score_and_answered():
    src = [SourceDocument("faq.txt", relevance_score=0.4), SourceDocument("b.md", relevance_score=0.9)]
    requestlog.record("bayar ukt lewat mana", "Lewat bank.", session_id="s1", sources=src)
    requestlog.record("siapa presiden mars", NO_ANSWER)

    first, second = rows()
    assert first["answered"] == 1 and first["top_score"] == 0.9
    assert [s["filename"] for s in json.loads(first["sources"])] == ["faq.txt", "b.md"]
    assert second["answered"] == 0


def test_lane_follows_sources():
    requestlog.record("a", "x", sources=[SourceDocument("faq.txt", retrieval_method="faq")])
    requestlog.record("b", "y", sources=[SourceDocument("doc.md", retrieval_method="hybrid")])
    assert [r["lane"] for r in rows()] == ["faq", "rag"]


def test_error_rows_have_no_answered_flag():
    requestlog.record("x", None, error="chat_failed")
    assert rows()[0]["answered"] is None


def test_purge_drops_only_expired_rows():
    requestlog.record("old", "a")
    requestlog.record("new", "b")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=400)).isoformat(timespec="seconds")
    with requestlog.connect() as conn:
        conn.execute("UPDATE requests SET ts = ? WHERE question = 'old'", (old_ts,))

    assert requestlog.purge(days=365) == 1
    assert [r["question"] for r in rows()] == ["new"]


def _age(question, days):
    ts = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with requestlog.connect() as conn:
        conn.execute("UPDATE requests SET ts = ? WHERE question = ?", (ts, question))
    return ts[:7]


def _read(path):
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_purge_archives_month_before_deleting():
    requestlog.record("old", "a", user={"id": "4611", "name": "Budi", "role": "mahasiswa"},
                      sources=[SourceDocument("faq.txt", relevance_score=0.7)])
    requestlog.record("new", "b")
    month = _age("old", 400)

    assert requestlog.purge(days=365) == 1
    [row] = _read(requestlog._archive_dir() / f"requests-{month}.jsonl.gz")
    assert row["question"] == "old" and row["user"]["name"] == "Budi"
    assert row["sources"][0]["filename"] == "faq.txt"  # JSON columns come out as objects


def test_archive_skips_current_month_and_keeps_existing_files():
    requestlog.record("last month", "a")
    requestlog.record("this month", "b")
    month = _age("last month", 40)

    [out] = requestlog.archive_closed_months()
    assert out.name == f"requests-{month}.jsonl.gz"
    assert [r["question"] for r in _read(out)] == ["last month"]
    assert requestlog.archive_closed_months() == []  # already archived: never rewritten
    assert len(rows()) == 2  # archiving deletes nothing


@pytest.mark.asyncio
async def test_log_never_raises(monkeypatch):
    monkeypatch.setattr(requestlog, "record", Mock(side_effect=OSError("disk full")))
    await requestlog.log("q", "a", time.perf_counter())


def _client(chain):  # noqa: ARG001 - routes patched by the caller
    from src.api import routes

    app = create_app()
    app.dependency_overrides[routes.get_vectorstore] = lambda: Mock()
    app.dependency_overrides[routes.get_settings] = lambda: Mock()
    app.dependency_overrides[routes.get_conversation_memory] = lambda: Mock(
        create_session=lambda: "s-new"
    )
    return TestClient(app)


def test_chat_route_logs_request(monkeypatch):
    from src.api import routes

    reply = SimpleNamespace(
        answer="Lewat bank.", session_id="s1", metadata={},
        sources=[SourceDocument("faq.txt", relevance_score=0.7)],
    )
    chain = Mock(chat=AsyncMock(return_value=reply))
    monkeypatch.setattr(routes, "get_chat_chain_for_method", lambda *a: chain)
    resp = _client(chain).post("/api/v1/chat", json={"question": "bayar ukt lewat mana"})

    assert resp.status_code == 200
    row = rows()[0]
    assert (row["question"], row["session_id"], row["answered"]) == ("bayar ukt lewat mana", "s1", 1)
    assert row["latency_ms"] is not None


def test_failed_chat_is_logged_as_error(monkeypatch):
    from src.api import routes

    chain = Mock(chat=AsyncMock(side_effect=RuntimeError("llm down")))
    monkeypatch.setattr(routes, "get_chat_chain_for_method", lambda *a: chain)
    resp = _client(chain).post("/api/v1/chat", json={"question": "halo agnes"})

    assert resp.status_code == 500
    assert rows()[0]["error"] == "chat_failed"


def test_stream_route_logs_full_answer(monkeypatch):
    from src.api import routes

    async def stream_chat(question, session_id, sources, user=None):  # noqa: ARG001
        sources.append(SourceDocument("faq.txt", relevance_score=0.5))
        for part in ["Lewat ", "bank."]:
            yield part

    chain = Mock(stream_chat=stream_chat)
    monkeypatch.setattr(routes, "get_chat_chain_for_method", lambda *a: chain)
    with _client(chain).stream("POST", "/api/v1/chat/stream", json={"question": "ukt"}) as resp:
        resp.read()

    row = rows()[0]
    assert (row["answer"], row["session_id"], row["top_score"]) == ("Lewat bank.", "s-new", 0.5)
