"""
Measure retrieval quality against tests/data/eval_unnes.jsonl.

    python scripts/eval_retrieval.py                 # bm25, semantic, hybrid
    python scripts/eval_retrieval.py --methods bm25  # no embedding server needed
    python scripts/eval_retrieval.py --methods hybrid,rerank --reranker BAAI/bge-reranker-v2-m3

Indexes documents/unnes into a throwaway in-memory Chroma with the configured
embedder, so the live collection is untouched. A question counts as a hit when
a top-k chunk contains one of its `expect` strings. `rerank` takes hybrid's top
3k candidates and keeps the reranker's top k. --json writes the run to a file so
runs can be compared (and shown on the dashboard later).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document  # noqa: E402

from src.config.settings import Settings  # noqa: E402
from src.ingestion.chunker import TextChunker  # noqa: E402
from src.ingestion.loader import DocumentLoaderFactory  # noqa: E402
from src.retrieval.bm25 import BM25Retriever  # noqa: E402

CASES = ROOT / "tests/data/eval_unnes.jsonl"
CORPUS = ROOT / "documents/unnes"


def load_cases() -> list[dict]:
    return [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line]


def load_chunks(settings: Settings) -> list[Document]:
    loader = DocumentLoaderFactory()
    chunker = TextChunker(settings.chunking.chunk_size, settings.chunking.chunk_overlap)
    docs = [doc for path in sorted(CORPUS.glob("*.txt")) for doc in loader.load(path)]
    return chunker.chunk_documents(docs)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def first_hit_rank(texts: list[str], expect: list[str]) -> int | None:
    """1-based rank of the first text containing an expected string."""
    wanted = [_norm(e) for e in expect]
    for rank, text in enumerate(texts, start=1):
        if any(w in _norm(text) for w in wanted):
            return rank
    return None


async def evaluate(
    name: str, search: Callable[[str], Awaitable[list[str]]], cases: list[dict]
) -> dict:
    ranks = [first_hit_rank(await search(c["q"]), c["expect"]) for c in cases]
    hits = sum(r is not None for r in ranks)
    return {
        "method": name,
        "hit_rate": hits / len(cases),
        "mrr": sum(1 / r for r in ranks if r) / len(cases),
        "misses": [c["q"] for c, r in zip(cases, ranks) if r is None],
    }


async def build_searchers(
    methods: list[str],
    chunks: list[Document],
    settings: Settings,
    k: int,
    reranker_model: str = "",
) -> dict[str, Callable[[str], Awaitable[list[str]]]]:
    searchers: dict[str, Callable[[str], Awaitable[list[str]]]] = {}

    if "bm25" in methods:
        bm25 = BM25Retriever(chunks, k=k)

        async def search_bm25(query: str) -> list[str]:
            return [doc.page_content for doc, _ in bm25.retrieve(query)]

        searchers["bm25"] = search_bm25

    if {"semantic", "hybrid", "rerank"} & set(methods):
        from src.core.embeddings import get_embeddings
        from src.core.vectorstore import VectorStoreManager
        from src.retrieval.hybrid import HybridRAGRetriever

        chroma = settings.chroma.model_copy(
            update={"in_memory": True, "collection": "eval_retrieval"}
        )
        store = VectorStoreManager(chroma, get_embeddings(settings))
        ids = await store.add_documents(chunks)
        if len(ids) != len(chunks):
            print(f"warning: only {len(ids)}/{len(chunks)} chunks embedded", file=sys.stderr)

        for method, weight in (("semantic", 1.0), ("hybrid", 0.5)):
            if method in methods:
                retriever = HybridRAGRetriever(
                    store, k=k, semantic_weight=weight, bm25_weight=1.0 - weight
                )

                async def search(query: str, r: HybridRAGRetriever = retriever) -> list[str]:
                    return [doc.content for doc in await r.retrieve(query)]

                searchers[method] = search

        if "rerank" in methods:
            from src.retrieval.reranker import Reranker

            wide = HybridRAGRetriever(store, k=k * 3, semantic_weight=0.5, bm25_weight=0.5)
            reranker = Reranker(model_name=reranker_model, top_k=k)

            async def search_rerank(query: str) -> list[str]:
                docs = reranker.rerank(query, await wide.retrieve(query))
                return [doc.content for doc in docs]

            searchers["rerank"] = search_rerank

    return searchers


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--methods", default="bm25,semantic,hybrid")
    parser.add_argument("--k", type=int)
    parser.add_argument("--reranker", help="cross-encoder for the rerank method")
    parser.add_argument("--json", type=Path, help="also write results to this file")
    args = parser.parse_args()

    settings = Settings()
    k = args.k or settings.retrieval.retrieval_k
    cases = load_cases()
    chunks = load_chunks(settings)
    reranker_model = args.reranker or settings.retrieval.reranker_model
    searchers = await build_searchers(
        args.methods.split(","), chunks, settings, k, reranker_model
    )

    print(f"{len(cases)} questions, {len(chunks)} chunks, k={k}")
    results = []
    for name, search in searchers.items():
        result = await evaluate(name, search, cases)
        results.append(result)
        print(f"\n{name}: hit@{k} {result['hit_rate']:.1%}  MRR {result['mrr']:.3f}")
        for question in result["misses"]:
            print(f"  miss: {question}")

    if args.json:
        run = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "k": k,
            "questions": len(cases),
            "chunks": len(chunks),
            "reranker": reranker_model if "rerank" in searchers else None,
            "results": results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
