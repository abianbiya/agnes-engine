"""
Draft paraphrases for FAQ questions with the configured LLM.

    python scripts/gen_paraphrases.py            # every question without paraphrases
    python scripts/gen_paraphrases.py --limit 10

Writes documents/faq/paraphrases.json ({question: [paraphrase, ...]}) after each
question, so it can be stopped and resumed. The output is a draft: review it
by hand before committing. Paraphrases that match a golden-set question are
dropped, or the eval would measure the paraphrase list instead of the system.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config.settings import Settings  # noqa: E402
from src.core.llm import get_llm  # noqa: E402
from src.retrieval.faq import load_entries  # noqa: E402

EVAL_SETS = [ROOT / "tests/data/eval_unnes.jsonl", ROOT / "tests/data/eval_faq_negatives.jsonl"]

PROMPT = """Kamu membantu menyusun FAQ chatbot layanan Universitas Negeri Semarang (UNNES).
Tulis {n} cara lain mahasiswa atau calon mahasiswa menanyakan hal yang sama dengan pertanyaan di bawah.
Variasikan: bahasa sehari-hari, kalimat pendek, singkatan umum (UKT, KRS, KTM), dan susunan kata berbeda.
Jangan menambah informasi atau syarat baru. Satu pertanyaan per baris, tanpa nomor, tanpa penjelasan.

Pertanyaan: {question}"""

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def clean(reply: str, question: str, n: int, banned: set[str]) -> list[str]:
    """Paraphrase lines from an LLM reply: no bullets, duplicates, original or eval questions."""
    seen = {_norm(question)} | banned
    out = []
    for line in reply.splitlines():
        line = _BULLET.sub("", line).strip().strip('"')
        key = _norm(line)
        if len(key.split()) < 2 or key in seen or line.endswith(":"):
            continue
        seen.add(key)
        out.append(line)
    return out[:n]


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--n", type=int, default=4, help="paraphrases per question")
    parser.add_argument("--limit", type=int, help="stop after this many questions")
    args = parser.parse_args()

    settings = Settings()
    out_path = ROOT / settings.retrieval.faq_dir / "paraphrases.json"
    done = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    banned = {
        _norm(json.loads(line)["q"])
        for path in EVAL_SETS
        for line in path.read_text(encoding="utf-8").splitlines() if line
    }
    todo = [e for e in load_entries(str(ROOT / settings.retrieval.faq_sources)) if not done.get(e.question)]
    todo = todo[: args.limit] if args.limit else todo

    llm = get_llm(settings.llm)
    for i, entry in enumerate(todo, start=1):
        reply = await llm.ainvoke(PROMPT.format(n=args.n, question=entry.question))
        done[entry.question] = clean(getattr(reply, "content", str(reply)), entry.question, args.n, banned)
        out_path.write_text(json.dumps(done, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[{i}/{len(todo)}] {entry.question[:60]} -> {len(done[entry.question])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
