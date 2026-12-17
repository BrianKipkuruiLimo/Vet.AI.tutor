"""Evaluate retrieval quality against the Phase 0 golden set.

Runs the same hybrid (vector + BM25, RRF-fused) retrieval the tutor uses, with
no LLM call, and reports recall@5, recall@20 and MRR overall and per category.

Relevance is decided only by the reviewed `sources` labels on each item: a
retrieved chunk counts as relevant when its source file matches one of the
item's labelled sources, and its page matches too when the label gives a page.
Items without any source label are counted and skipped, because answer-word
overlap is not a trustworthy substitute for a reviewed label.

Usage:
    python scripts/evaluate_retrieval.py
    python scripts/evaluate_retrieval.py --split heldout
    python scripts/evaluate_retrieval.py --mode vector --repeat 2
    python scripts/evaluate_retrieval.py --min-recall 0.5   # CI gate on recall@5
"""
import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vet_ai_tutor.config import (  # noqa: E402
    EMBEDDING_MODEL, RETRIEVAL_CANDIDATES, VECTOR_BACKEND, VECTOR_PATH,
)

RECALL_KS = (5, 20)


def _normalise_page(value):
    if value is None or value == "":
        return None
    return str(value)


def load_items(path: Path):
    """Load golden-set items, normalising legacy `source`/`page` into `sources`."""
    data = json.loads(path.read_text(encoding="utf8"))
    items = data.get("items", []) if isinstance(data, dict) else data
    for item in items:
        sources = item.get("sources") or []
        if not sources and item.get("source"):
            sources = [{"file": item["source"], "page": item.get("page")}]
        item["sources"] = sources
    return data, items


def source_is_reviewed(item: dict) -> bool:
    return bool(
        item.get("sources")
        and item.get("source_review_status") == "reviewed"
        and item.get("reviewed_by")
    )


def validate_dataset_metadata(meta: dict, items: list) -> None:
    declared_count = meta.get("item_count")
    if declared_count is not None and declared_count != len(items):
        raise ValueError(f"Golden-set item_count is {declared_count}, but found {len(items)} items")
    target_counts = meta.get("target_counts")
    if target_counts:
        actual = {}
        for item in items:
            category = item.get("category", "uncategorised")
            actual[category] = actual.get(category, 0) + 1
        if target_counts != actual:
            raise ValueError(f"Golden-set target_counts do not match items: expected {target_counts}, found {actual}")


def is_relevant(doc, item) -> bool:
    meta = getattr(doc, "metadata", {}) or {}
    source = str(meta.get("source") or meta.get("source_file") or "")
    if not source:
        return False
    chunk_file = os.path.basename(source)
    chunk_page = _normalise_page(meta.get("page"))
    for labelled in item["sources"]:
        if os.path.basename(str(labelled.get("file", ""))) != chunk_file:
            continue
        page = _normalise_page(labelled.get("page"))
        if page is None or page == chunk_page:
            return True
    return False


def first_relevant_rank(docs, item):
    for rank, doc in enumerate(docs, start=1):
        if is_relevant(doc, item):
            return rank
    return None


def score(ranks: dict) -> dict:
    """Recall@5/20 and MRR over {item_id: rank-or-None}."""
    total = len(ranks)
    if not total:
        return {"questions": 0, "recall@5": None, "recall@20": None, "mrr": None}
    result: dict = {"questions": total}
    for k in RECALL_KS:
        hits = sum(1 for r in ranks.values() if r is not None and r <= k)
        result[f"recall@{k}"] = round(hits / total, 4)
    result["mrr"] = round(sum(1.0 / r for r in ranks.values() if r is not None) / total, 4)
    return result


def run_once(tutor, items, mode: str, top: int):
    results, ranks = [], {}
    t0 = time.time()
    for item in items:
        question = item.get("question", "")
        docs = (tutor.retrieve(question, top) if mode == "hybrid"
                else tutor._vector_search(question, top))
        rank = first_relevant_rank(docs, item)
        ranks[item["id"]] = rank
        results.append({
            "id": item["id"],
            "category": item.get("category", "uncategorised"),
            "question": question,
            "rank": rank,
            "retrieved": [
                {
                    "source": (getattr(d, "metadata", {}) or {}).get("source", ""),
                    "page": (getattr(d, "metadata", {}) or {}).get("page"),
                    "chunk": (getattr(d, "metadata", {}) or {}).get("chunk"),
                }
                for d in docs
            ],
        })
    overall = score(ranks)
    by_category = {}
    for category in sorted({item.get("category", "uncategorised") for item in items}):
        subset = {i["id"]: ranks[i["id"]] for i in items
                  if i.get("category", "uncategorised") == category}
        by_category[category] = score(subset)
    return overall, by_category, results, time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qa", default="data/eval/golden_v2.json", help="golden-set JSON file")
    p.add_argument("--split", choices=("all", "tune", "heldout"), default="all")
    p.add_argument("--mode", choices=("hybrid", "vector"), default="hybrid")
    p.add_argument("--top", type=int, default=max(RECALL_KS + (RETRIEVAL_CANDIDATES,)),
                   help="passages retrieved per question (default: max(recall k, candidates))")
    p.add_argument("--repeat", type=int, default=2, help="runs to compare for variance")
    p.add_argument("--limit", type=int, help="evaluate only the first N labelled items")
    p.add_argument("--min-recall", type=float,
                   help="exit with status 1 if recall@5 is below this")
    args = p.parse_args()
    if args.repeat < 1:
        p.error("--repeat must be at least 1")

    qa_path = Path(args.qa)
    if not qa_path.exists():
        raise SystemExit(f"Golden set not found: {qa_path}")
    meta, items = load_items(qa_path)
    validate_dataset_metadata(meta, items)
    if args.split != "all":
        items = [i for i in items if i.get("split") == args.split]
    labelled = [i for i in items if source_is_reviewed(i)]
    unlabelled = len(items) - len(labelled)
    labelled = labelled[: args.limit] if args.limit else labelled
    print(f"Loaded {len(items)} items from {qa_path} (split={args.split}); "
          f"{len(labelled)} labelled, {unlabelled} unlabelled")
    if meta.get("review_status"):
        print(f"Golden-set review status: {meta['review_status']}")
    if not labelled:
        raise SystemExit(
            f"No source-labelled items to score. Add reviewed `sources` labels "
            f"(file, page) to {qa_path} first."
        )

    from vet_ai_tutor.core import Tutor
    tutor = Tutor(llm=None, vector_path=VECTOR_PATH)  # retrieval only; no LLM calls
    if tutor.db is None:
        raise SystemExit("Vectorstore not loaded. Run scripts/rebuild_vectorstore.py first.")
    if tutor.index_warning:
        print(f"WARNING: {tutor.index_warning}")

    print(f"\nEvaluating {args.mode} retrieval, top={args.top}, {tutor.doc_count} chunks "
          f"({EMBEDDING_MODEL} + {VECTOR_BACKEND})")
    runs = []
    for run in range(args.repeat):
        overall, by_category, results, elapsed = run_once(tutor, labelled, args.mode, args.top)
        overall["avg_latency_s"] = round(elapsed / max(1, len(labelled)), 2)
        runs.append({"summary": overall, "by_category": by_category, "results": results})
        print(f"\n{'=' * 70}")
        print(f"RUN {run + 1}/{args.repeat} ({args.mode})")
        print(f"{'=' * 70}")
        print(f"  Questions:  {overall['questions']}")
        print(f"  Recall@5:   {overall['recall@5']:.1%}")
        print(f"  Recall@20:  {overall['recall@20']:.1%}")
        print(f"  MRR:        {overall['mrr']:.3f}")
        print(f"  Latency:    {overall['avg_latency_s']}s per query")
        for category, stats in by_category.items():
            print(f"    {category:15} n={stats['questions']:<3} "
                  f"R@5={stats['recall@5']:.1%}  R@20={stats['recall@20']:.1%}  "
                  f"MRR={stats['mrr']:.3f}")

    delta = None
    if len(runs) > 1:
        first = runs[0]["summary"]
        delta = {key: round(abs(first[key] - runs[-1]["summary"][key]), 4)
                 for key in ("recall@5", "recall@20", "mrr")}
        print(f"\nRun-to-run difference: {delta}")

    out_dir = Path("data/eval/baselines") / date.today().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"retrieval_{args.mode}_{args.split}_{int(time.time() * 1000)}.json"
    out_path.write_text(json.dumps({
        "config": {
            "mode": args.mode, "top": args.top, "split": args.split,
            "embedding_model": EMBEDDING_MODEL, "backend": VECTOR_BACKEND,
            "chunks": tutor.doc_count, "labelled_items": len(labelled),
            "unlabelled_items": unlabelled, "review_status": meta.get("review_status"),
        },
        "runs": runs,
        "run_to_run_delta": delta,
    }, indent=2), encoding="utf8")
    print(f"\n  Results saved: {out_path}")

    recall_at_5 = runs[0]["summary"]["recall@5"]
    if args.min_recall is not None and recall_at_5 is not None and recall_at_5 < args.min_recall:
        print(f"FAIL: recall@5 {recall_at_5:.1%} is below {args.min_recall:.1%}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
