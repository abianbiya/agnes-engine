"""FAQ fast path: parsing, query expansion, matching, and the chain shortcut."""

import importlib.util
import json
import re
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableLambda

from src.chat.chain import RAGChatChain
from src.chat.memory import ConversationMemory
from src.config.settings import Settings
from src.retrieval.faq import FAQEntry, FAQMatcher, Synonyms, load_entries, parse_faq

ROOT = Path(__file__).parents[2]

FAQ_TEXT = """Intro line that is not an entry.

### Question:
Bagaimana cara membayar UKT?
Answer:
Bayar lewat bank mitra dengan nomor ""VA"" anda.


### Question:
Kapan KTM dibagikan?
Answer:
Saat PKKMB.
"""


def overlap(pairs):
    """Stand-in cross-encoder: word overlap with the candidate, 0..1."""
    def words(t):
        return set(re.findall(r"\w+", t.lower()))
    return [len(words(q) & words(t)) / len(words(t)) for q, t in pairs]


def matcher(threshold=0.5, synonyms=None, variants=()):
    entries = [
        FAQEntry("Bagaimana cara membayar UKT?", "Lewat bank.", "faq.txt", tuple(variants)),
        FAQEntry("Kapan KTM dibagikan?", "Saat PKKMB.", "faq.txt"),
    ]
    return FAQMatcher(entries, overlap, threshold, synonyms)


def test_parse_faq_splits_entries_and_undoubles_quotes():
    entries = parse_faq(FAQ_TEXT, "faq.txt")
    assert [e.question for e in entries] == ["Bagaimana cara membayar UKT?", "Kapan KTM dibagikan?"]
    assert entries[0].answer == 'Bayar lewat bank mitra dengan nomor "VA" anda.'
    assert entries[1].answer == "Saat PKKMB."


def test_real_faq_files_parse():
    entries = load_entries(str(ROOT / "documents/unnes/*.txt"))
    assert len(entries) > 150
    assert all(e.question and e.answer and "### Question" not in e.answer for e in entries)


def test_load_entries_attaches_paraphrases(tmp_path):
    (tmp_path / "faq.txt").write_text(FAQ_TEXT, encoding="utf-8")
    para = tmp_path / "p.json"
    para.write_text(json.dumps({"Kapan KTM dibagikan?": ["ktm kapan jadi"]}), encoding="utf-8")
    entries = load_entries(str(tmp_path / "*.txt"), para)
    assert entries[1].variants == ("ktm kapan jadi",)


def test_synonyms_expand_both_ways_and_informal_one_way():
    syn = Synonyms({"ukt": "uang kuliah tunggal"}, {"gimana": "bagaimana"})
    assert syn.expand("gimana bayar UKT") == "gimana bayar UKT uang kuliah tunggal bagaimana"
    assert syn.expand("uang kuliah tunggal mahal") == "uang kuliah tunggal mahal ukt"
    assert syn.expand("halo") == "halo"
    assert syn.spell_out("gimana bayar UKT") == "gimana bayar UKT uang kuliah tunggal"


def test_match_returns_entry_above_threshold_only():
    m = matcher(threshold=0.5)
    assert m.match("cara membayar ukt").entry.question == "Bagaimana cara membayar UKT?"
    assert m.match("resep nasi goreng") is None


def test_paraphrase_can_win_and_entries_are_deduplicated():
    m = matcher(threshold=0.9, variants=["bayar kuliah lewat mana"])
    hit = m.match("bayar kuliah lewat mana")
    assert hit.matched == "bayar kuliah lewat mana" and hit.entry.answer == "Lewat bank."
    assert len({r.entry.question for r in m.rank("bayar ukt", n=5)}) == len(m.rank("bayar ukt", n=5))


class _NoRetrieval:
    async def retrieve(self, query):
        raise AssertionError("RAG lane must not run on an FAQ hit")


def _chain(faq, answer="rag answer"):
    llm = RunnableLambda(lambda _: answer)
    return RAGChatChain(llm, _NoRetrieval(), ConversationMemory(), faq=faq)


@pytest.mark.asyncio
async def test_chain_answers_faq_hit_verbatim():
    chain = _chain(matcher())
    reply = await chain.chat("cara membayar ukt")
    assert reply.answer == "Lewat bank."
    assert reply.metadata["lane"] == "faq"
    assert reply.sources[0].retrieval_method == "faq"
    assert chain.memory.get_messages(reply.session_id)[-1].content == "Lewat bank."


@pytest.mark.asyncio
async def test_chain_stream_answers_faq_hit():
    chain = _chain(matcher())
    sources = []
    text = "".join([c async for c in chain.stream_chat("cara membayar ukt", sources=sources)])
    assert text == "Lewat bank."
    assert sources[0].section == "Bagaimana cara membayar UKT?"


class _Retriever:
    async def retrieve(self, query):
        return []


@pytest.mark.asyncio
async def test_follow_up_with_history_skips_faq():
    chain = RAGChatChain(RunnableLambda(lambda _: "rag answer"), _Retriever(), ConversationMemory(), faq=matcher())
    session = chain.memory.create_session()
    chain.memory.add_exchange(session, "halo", "halo juga")
    reply = await chain.chat("kalau cara membayar ukt?", session_id=session)
    assert reply.answer == "rag answer"


@pytest.mark.asyncio
async def test_broken_matcher_falls_back_to_rag():
    class Broken:
        def match(self, query):
            raise RuntimeError("model gone")

    chain = RAGChatChain(RunnableLambda(lambda _: "rag answer"), _Retriever(), ConversationMemory(), faq=Broken())
    assert (await chain.chat("cara membayar ukt")).answer == "rag answer"


def test_shipped_paraphrases_do_not_leak_eval_questions():
    def norm(t):
        return " ".join(re.findall(r"\w+", t.lower()))

    faq_dir = ROOT / Settings().retrieval.faq_dir
    paraphrases = json.loads((faq_dir / "paraphrases.json").read_text(encoding="utf-8"))
    shipped = {norm(p) for ps in paraphrases.values() for p in ps}
    for name in ("eval_unnes.jsonl", "eval_faq_negatives.jsonl"):
        lines = (ROOT / "tests/data" / name).read_text(encoding="utf-8").splitlines()
        assert not shipped & {norm(json.loads(line)["q"]) for line in lines if line}


def test_paraphrase_cleaner():
    path = ROOT / "scripts/gen_paraphrases.py"
    spec = importlib.util.spec_from_file_location("gen_paraphrases", path)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    reply = 'Berikut variasinya:\n1. Bayar UKT di mana?\n- "bayar ukt di mana"\n* gimana cara bayar ukt\nukt\nsoal ujian'
    assert gen.clean(reply, "Bagaimana cara membayar UKT?", 4, {"soal ujian"}) == [
        "Bayar UKT di mana?", "gimana cara bayar ukt",
    ]
