"""Regression checks for review findings, against fakes and in-memory Chroma."""

import asyncio
import io
import json
import uuid
import zipfile
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from src.api.app import create_app
from src.api.dependencies import (
    get_conversation_memory,
    get_ingestion_pipeline,
    get_settings,
    get_vectorstore,
)
from src.api.routes import _sse
from src.chat.chain import RAGChatChain
from src.chat.memory import ConversationMemory
from src.chat.prompts import strip_source_mentions
from src.core.vectorstore import VectorStoreManager
from src.ingestion.chunker import TextChunker
from src.ingestion.loader import DocumentLoaderFactory
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.retriever import RetrievedDocument


def _llm(answer="answer", delay=0.0):
    async def call(_prompt):
        await asyncio.sleep(delay)
        return answer

    return RunnableLambda(func=lambda _: answer, afunc=call)


class _Retriever:
    async def retrieve(self, query):
        await asyncio.sleep(0.01 if query == "first" else 0.03)
        return [RetrievedDocument(query, {"file_name": f"{query}.md"}, 1.0, query)]


@pytest.mark.asyncio
async def test_concurrent_chats_keep_their_own_sources():
    chain = RAGChatChain(_llm(delay=0.1), _Retriever(), ConversationMemory())
    first, second = await asyncio.gather(chain.chat("first"), chain.chat("second"))
    assert first.sources[0].filename == "first.md"
    assert second.sources[0].filename == "second.md"


@pytest.mark.asyncio
async def test_stream_keeps_layout_and_reports_sources():
    llm = _llm("Satu [1]\n\n  - dua\nSumber: faq.txt\ntiga")
    chain = RAGChatChain(llm, _Retriever(), ConversationMemory())
    sources = []
    text = "".join([c async for c in chain.stream_chat("first", sources=sources)])
    assert text == "Satu\n\n  - dua\ntiga"
    assert [s.filename for s in sources] == ["first.md"]


def test_sse_multiline_is_spec_framed():
    assert _sse("a\n") == "data: a\ndata: \n\n"
    assert _sse("{}", event="session") == "event: session\ndata: {}\n\n"


@pytest.mark.parametrize(
    "text",
    [
        "Siapkan dokumen 2 lembar dan fotokopi KTP.",
        "Jadwal ada di SIAKAD (lihat menu Akademik > Jadwal).",
        "Dokumen: KTP dan KK.",
        "Lampirkan berkas (dokumen wajib diunggah).",
        "1. Langkah\n   - sub langkah",
    ],
)
def test_scrubber_keeps_real_answers(text):
    assert strip_source_mentions(text) == text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Dokumen 2: UKT dibayar.", "UKT dibayar."),
        ("Menurut Dokumen 1, UKT dibayar.", "UKT dibayar."),
        ("UKT dibayar (lihat dokumen 2).", "UKT dibayar."),
        ("UKT dibayar (Document 3).", "UKT dibayar."),
    ],
)
def test_scrubber_removes_citations(text, expected):
    assert strip_source_mentions(text) == expected


def test_idle_sessions_expire_on_chat_path():
    memory = ConversationMemory(session_timeout=1)
    memory.get_messages("old")
    memory.last_accessed["old"] -= timedelta(days=1)
    memory.get_messages("new")
    assert memory.list_sessions() == ["new"]


class _Flaky(DeterministicFakeEmbedding):
    failing: bool = False

    def embed_documents(self, texts):
        if self.failing and any("POISON" in t for t in texts):
            raise RuntimeError("NaN")
        return super().embed_documents(texts)


def _pipeline(embeddings):
    settings = SimpleNamespace(
        in_memory=True, collection=f"c{uuid.uuid4().hex}", host="x", port=1
    )
    store = VectorStoreManager(settings, embeddings)
    chunker = TextChunker(chunk_size=100, chunk_overlap=0)
    return IngestionPipeline(DocumentLoaderFactory(), chunker, store), store


def _paragraphs(word, poison=False):
    return "\n\n".join(
        f"{word} {i} {'POISON ' if poison and i else ''}" + "x" * 60 for i in range(5)
    )


@pytest.mark.asyncio
async def test_partial_reingest_keeps_previous_version(tmp_path):
    embeddings = _Flaky(size=8)
    pipeline, store = _pipeline(embeddings)
    path = tmp_path / "faq.txt"
    path.write_text(_paragraphs("old"))
    assert (await pipeline.ingest_file(path)).num_chunks_stored == 5

    path.write_text(_paragraphs("new", poison=True))
    embeddings.failing = True
    result = await pipeline.ingest_file(path)

    stored = store.collection.get()["documents"]
    assert not result.success and "previous version kept" in result.error
    assert len(stored) == 5 and all(t.startswith("old") or "old" in t for t in stored)


@pytest.mark.asyncio
async def test_stored_source_is_the_file_name(tmp_path):
    pipeline, store = _pipeline(_Flaky(size=8))
    path = tmp_path / "faq.txt"
    path.write_text(_paragraphs("old"))
    await pipeline.ingest_file(path)
    assert {m["source"] for m in store.collection.get()["metadatas"]} == {"faq.txt"}


@pytest.fixture
def api(monkeypatch):
    app = create_app()
    pipeline = AsyncMock()
    pipeline.ingest_file.return_value = SimpleNamespace(
        success=True, file_path="/tmp/x/a.txt", num_chunks_created=1,
        num_chunks_stored=1, num_documents_loaded=1, error=None,
    )
    settings = Mock()
    settings.chunking.max_file_size_mb = 1
    memory = Mock(create_session=Mock(return_value="generated"))
    app.dependency_overrides[get_ingestion_pipeline] = lambda: pipeline
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_conversation_memory] = lambda: memory
    app.dependency_overrides[get_vectorstore] = lambda: Mock()
    return TestClient(app), pipeline, monkeypatch


def test_upload_over_limit_rejected(api):
    client, pipeline, _ = api
    body = b"x" * (1024 * 1024 + 1)
    response = client.post("/api/v1/ingest", files={"file": ("a.txt", body)})
    assert response.status_code == 400
    pipeline.ingest_file.assert_not_called()


def test_response_hides_temp_path(api):
    client, _, _ = api
    response = client.post("/api/v1/ingest", files={"file": ("a.txt", b"hello")})
    assert response.json()["file_path"] == "a.txt"


def test_zip_extracted_total_is_capped(api):
    client, pipeline, _ = api
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for i in range(6):  # 6 x 0.9 MB is over the 4 MB extraction cap
            archive.writestr(f"f{i}.txt", b"x" * 900_000)
    response = client.post(
        "/api/v1/ingest/batch", files={"files": ("a.zip", buffer.getvalue())}
    )
    reasons = [r["error_message"] for r in response.json()]
    assert "archive too large when extracted" in reasons
    assert pipeline.ingest_file.await_count == 4


def test_stream_announces_generated_session_first(api):
    client, _, monkeypatch = api
    chain = Mock()

    async def stream(question, session_id, sources, user=None):
        yield "halo\n"

    chain.stream_chat = stream
    monkeypatch.setattr("src.api.routes.get_chat_chain_for_method", lambda *a: chain)
    text = client.post("/api/v1/chat/stream", json={"question": "hai"}).text
    first = text.split("\n\n")[0].split("\n")
    assert first[0] == "event: session"
    assert json.loads(first[1].removeprefix("data: ")) == {"session_id": "generated"}
    assert "event: sources" in text


def test_oversized_request_gets_413(api):
    client, _, _ = api
    response = client.post(
        "/api/v1/ingest/text",
        content=b"{}",
        headers={"content-length": str(10**12), "content-type": "application/json"},
    )
    assert response.status_code == 413
