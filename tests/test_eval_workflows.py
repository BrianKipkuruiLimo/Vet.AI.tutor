import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_labels_require_reviewer_identity(tmp_path, monkeypatch):
    review = load_script("review_qa_sources")

    class Doc:
        page_content = "The answer is in this passage."
        metadata = {"source": "lecture.pdf", "page": 4}

    item = {"id": "q1", "question": "Where is the answer?", "answer": "Here"}
    document = {"items": [item]}
    monkeypatch.setattr("builtins.input", lambda _prompt: "1")
    review.review(
        [item], lambda _question, _n: [Doc()], tmp_path / "golden.json", 1, False,
        sources_style=True, reviewer="Reviewer One", document=document,
    )

    assert item["sources"] == [{"file": "lecture.pdf", "page": 4}]
    assert item["reviewed_by"] == "Reviewer One"
    assert item["source_review_status"] == "reviewed"
    assert review.needs_review(item, False) is False


def test_retrieval_evaluation_requires_reviewed_source_labels():
    evaluate = load_script("evaluate_retrieval")
    source = {"file": "lecture.pdf", "page": 4}
    assert not evaluate.source_is_reviewed({"sources": [source]})
    assert not evaluate.source_is_reviewed({
        "sources": [source], "source_review_status": "reviewed",
    })
    assert evaluate.source_is_reviewed({
        "sources": [source], "source_review_status": "reviewed", "reviewed_by": "Reviewer One",
    })


def test_dataset_metadata_count_mismatch_fails():
    evaluate = load_script("evaluate_retrieval")
    with pytest.raises(ValueError, match="item_count"):
        evaluate.validate_dataset_metadata({"item_count": 160}, [{"id": "q1"}])
