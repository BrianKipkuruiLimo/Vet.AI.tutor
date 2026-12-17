import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("benchmark", ROOT / "scripts" / "benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_percentile_uses_nearest_rank():
    assert benchmark.percentile([4, 1, 3, 2], 0.50) == 2
    assert benchmark.percentile([4, 1, 3, 2], 0.95) == 4
    assert benchmark.percentile([], 0.95) is None


def test_required_fact_recall_uses_only_reviewed_facts():
    assert benchmark.required_fact_recall(["Mechanism", "clinical signs"], "Mechanism explained.") == 0.5
    assert benchmark.required_fact_recall([], "Detailed answer.") is None


def test_timed_stream_answer_reports_answer_sources_and_latency():
    docs = [object()]

    class Tutor:
        def ask_stream(self, question, remember):
            assert question == "question" and not remember
            yield "", docs
            yield "A complete answer.", docs

    result = benchmark.timed_stream_answer(Tutor(), "question")
    assert result["answer"] == "A complete answer."
    assert result["docs"] == docs
    assert result["error"] is None
    assert 0 <= result["ttft_seconds"] <= result["complete_seconds"]


def test_timed_stream_answer_records_failures():
    class Tutor:
        def ask_stream(self, question, remember):
            raise RuntimeError("model unavailable")
            yield

    result = benchmark.timed_stream_answer(Tutor(), "question")
    assert result["answer"] == "ERROR: model unavailable"
    assert result["error"] == "model unavailable"


def test_benchmark_rejects_nonpositive_concurrency():
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--concurrency", "0"])
