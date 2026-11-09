"""The retrieval eval set must stay answerable as the corpus changes."""

import importlib.util
from pathlib import Path

from src.config.settings import Settings

_path = Path(__file__).parents[2] / "scripts/eval_retrieval.py"
_spec = importlib.util.spec_from_file_location("eval_retrieval", _path)
evr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evr)


def test_every_expected_answer_exists_in_a_chunk():
    chunks = [doc.page_content for doc in evr.load_chunks(Settings())]
    missing = [
        case["q"] for case in evr.load_cases()
        if evr.first_hit_rank(chunks, case["expect"]) is None
    ]
    assert not missing


def test_first_hit_rank():
    assert evr.first_hit_rank(["x", "A  b"], ["a b"]) == 2
    assert evr.first_hit_rank(["x"], ["y"]) is None
