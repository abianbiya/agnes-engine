"""
Tune the FAQ fast-path threshold.

    python scripts/eval_faq.py
    python scripts/eval_faq.py --reranker BAAI/bge-reranker-v2-m3 --json eval/runs/faq.json

Positives come from tests/data/eval_unnes.jsonl. A positive is "answerable" when
one of its expect strings is in some FAQ entry (question or answer); the fast
path is right only when its top entry is one of those. Positives the FAQ can't
answer, and every case in tests/data/eval_faq_negatives.jsonl, must not fire.

For each threshold it prints how many answerable questions got the right
curated answer (coverage) and how many fired wrongly. Pick the lowest
threshold with zero wrong fires: a wrong verbatim answer is worse than RAG.
Runs offline: BM25 + reranker, no embedding server.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config.settings import Settings  # noqa: E402
from src.retrieval.faq import FAQEntry, FAQMatcher, Synonyms, load_entries  # noqa: E402
from src.retrieval.reranker import Reranker  # noqa: E402

POSITIVES = ROOT / "tests/data/eval_unnes.jsonl"
NEGATIVES = ROOT / "tests/data/eval_faq_negatives.jsonl"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def matches(entry: FAQEntry, expect: list[str]) -> bool:
    text = _norm(entry.question + " " + entry.answer)
    return any(_norm(e) in text for e in expect)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--reranker", help="cross-encoder (default: RERANKER_MODEL)")
    parser.add_argument("--json", type=Path, help="also write results to this file")
    args = parser.parse_args()

    settings = Settings().retrieval
    faq_dir = ROOT / settings.faq_dir
    entries = load_entries(str(ROOT / settings.faq_sources), faq_dir / "paraphrases.json")
    model_name = args.reranker or settings.reranker_model
    scorer = Reranker(model_name=model_name).model.predict
    matcher = FAQMatcher(entries, scorer, 1.0, Synonyms.load(faq_dir / "abbreviations.json"))

    cases = []  # (question, kind, top match, candidate recall)
    for case in load(POSITIVES):
        answerable = any(matches(e, case["expect"]) for e in entries)
        ranked = matcher.rank(case["q"], n=20)
        top = ranked[0] if ranked else None
        cases.append({
            "q": case["q"],
            "kind": "answerable" if answerable else "not_in_faq",
            "score": top.score if top else 0.0,
            "top_right": bool(top and matches(top.entry, case["expect"])),
            "in_candidates": any(matches(m.entry, case["expect"]) for m in ranked),
            "top_question": top.entry.question if top else None,
        })
    for case in load(NEGATIVES):
        top = (matcher.rank(case["q"], n=1) or [None])[0]
        cases.append({
            "q": case["q"], "kind": "negative", "score": top.score if top else 0.0,
            "top_right": False, "in_candidates": False,
            "top_question": top.entry.question if top else None,
        })

    answerable = [c for c in cases if c["kind"] == "answerable"]
    print(f"{len(entries)} FAQ entries, {sum(len(e.variants) for e in entries)} paraphrases, {model_name}")
    print(f"{len(answerable)} answerable, {sum(c['kind'] == 'not_in_faq' for c in cases)} not in FAQ, "
          f"{sum(c['kind'] == 'negative' for c in cases)} negatives")
    print(f"right entry in candidates: {sum(c['in_candidates'] for c in answerable)}/{len(answerable)}, "
          f"ranked first: {sum(c['top_right'] for c in answerable)}/{len(answerable)}\n")

    sweep = []
    print("threshold  coverage  wrong_fires")
    for t in THRESHOLDS:
        fired = [c for c in cases if c["score"] >= t]
        right = sum(c["top_right"] for c in fired)
        wrong = len(fired) - right
        sweep.append({"threshold": t, "right": right, "wrong": wrong})
        print(f"{t:>9}  {right:>3}/{len(answerable):<4}  {wrong}")

    print("\nper question (score, ok?, question -> top FAQ question):")
    for c in sorted(cases, key=lambda c: -c["score"]):
        ok = {"answerable": "ok" if c["top_right"] else "WRONG"}.get(c["kind"], c["kind"])
        print(f"  {c['score']:.3f} {ok:<10} {c['q']}  ->  {(c['top_question'] or '')[:70]}")

    if args.json:
        run = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reranker": model_name, "entries": len(entries), "sweep": sweep, "cases": cases,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
