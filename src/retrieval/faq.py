"""
FAQ fast path.

FAQ entries ("### Question:" / "Answer:" blocks) are matched on their question
and its paraphrases, never on the answer. BM25 picks candidates, a
cross-encoder scores (query, question variant) pairs, and a top score at or
above the threshold returns the curated answer verbatim. Anything lower falls
through to normal RAG.
"""

from __future__ import annotations

import glob
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

from langchain_core.documents import Document

from src.retrieval.bm25 import BM25Retriever

_BLOCK = re.compile(
    r"^###[ \t]*Question:[ \t]*\n(?P<q>.+?)\n[ \t]*Answer:[ \t]*\n(?P<a>.*?)(?=^###[ \t]*Question:|\Z)",
    re.MULTILINE | re.DOTALL,
)
_WORD = re.compile(r"\w+")

# (query, text) pairs -> relevance scores; CrossEncoder.predict fits.
Scorer = Callable[[list[tuple[str, str]]], Sequence[float]]


@dataclass(frozen=True)
class FAQEntry:
    question: str
    answer: str
    source: str
    variants: tuple[str, ...] = ()


@dataclass(frozen=True)
class FAQMatch:
    entry: FAQEntry
    score: float
    matched: str  # the question or paraphrase that scored best


def _clean(text: str) -> str:
    # The FAQ files are a CSV export: quotes inside fields come out doubled.
    return text.replace('""', '"').strip()


def parse_faq(text: str, source: str) -> list[FAQEntry]:
    return [
        FAQEntry(_clean(m["q"]), _clean(m["a"]), source)
        for m in _BLOCK.finditer(text)
        if m["a"].strip()
    ]


def load_entries(pattern: str, paraphrases: Optional[Path] = None) -> list[FAQEntry]:
    """Parse every FAQ file matching pattern and attach reviewed paraphrases."""
    extra = {}
    if paraphrases and paraphrases.exists():
        extra = json.loads(paraphrases.read_text(encoding="utf-8"))
    return [
        replace(entry, variants=tuple(extra.get(entry.question, ())))
        for path in sorted(glob.glob(pattern))
        for entry in parse_faq(Path(path).read_text(encoding="utf-8"), Path(path).name)
    ]


@dataclass(frozen=True)
class Synonyms:
    """abbreviations expand both ways (UKT <-> uang kuliah tunggal); informal one way."""

    abbreviations: dict[str, str]
    informal: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> "Synonyms":
        if not path.exists():
            return cls({}, {})
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data.get("abbreviations", {}), data.get("informal", {}))

    def spell_out(self, query: str) -> str:
        """Query plus the full form of each abbreviation in it (for the reranker)."""
        words = set(_WORD.findall(query.lower()))
        extra = [full for short, full in self.abbreviations.items() if short in words]
        return " ".join([query, *extra])

    def expand(self, query: str) -> str:
        """spell_out, plus abbreviations of spelled-out terms and formal words (for BM25)."""
        low = query.lower()
        words = set(_WORD.findall(low))
        extra = [short for short, full in self.abbreviations.items() if full in low]
        extra += [formal for word, formal in self.informal.items() if word in words]
        return " ".join([self.spell_out(query), *extra])


class FAQMatcher:
    def __init__(
        self,
        entries: list[FAQEntry],
        scorer: Scorer,
        threshold: float,
        synonyms: Optional[Synonyms] = None,
        candidates: int = 20,
    ) -> None:
        self.entries = entries
        self.scorer = scorer
        self.threshold = threshold
        self.synonyms = synonyms or Synonyms({}, {})
        docs = [
            Document(page_content=text, metadata={"entry": i})
            for i, entry in enumerate(entries)
            for text in (entry.question, *entry.variants)
        ]
        self._bm25 = BM25Retriever(docs, k=candidates)

    def rank(self, query: str, n: int = 5) -> list[FAQMatch]:
        """Best entries for query by cross-encoder score, one per entry."""
        hits = [doc for doc, _ in self._bm25.retrieve(self.synonyms.expand(query))]
        if not hits:
            return []
        # Spelled out: on the eval set this took "ALT ... unit apa" from the old
        # ULT entry to the ALT one, and wrong fires at >= 0.4 from 2 to 0.
        spelled = self.synonyms.spell_out(query)
        scores = self.scorer([(spelled, doc.page_content) for doc in hits])
        best: dict[int, FAQMatch] = {}
        for doc, score in zip(hits, scores):
            i = doc.metadata["entry"]
            if i not in best or score > best[i].score:
                best[i] = FAQMatch(self.entries[i], float(score), doc.page_content)
        return sorted(best.values(), key=lambda m: m.score, reverse=True)[:n]

    def match(self, query: str) -> Optional[FAQMatch]:
        """The top entry if it clears the threshold, else None (use RAG)."""
        top = self.rank(query, n=1)
        return top[0] if top and top[0].score >= self.threshold else None
