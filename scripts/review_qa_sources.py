#!/usr/bin/env python3
"""Attach the correct source passage to each evaluation question.

For every QA item without a reviewed source, this shows the question, the
reference answer and the top passages the current index retrieves. A reviewer
who knows the material picks the passage that actually answers the question.
Golden-set items (`{"items": [...]}`) get `sources: [{file, page}]` entries;
legacy question lists get `source` / `page` (or `slide`). Progress is saved
after every answer, so the review can be stopped and resumed.

Keys:  1-9  pick that passage      n  none of them is correct
       m    type a source manually  s  skip for now      q  save and quit

Usage:
    python scripts/review_qa_sources.py --qa data/eval/golden_v2.json --reviewer "Dr. Kirui"
    python scripts/review_qa_sources.py --candidates 5 --all   # re-review everything
    python scripts/review_qa_sources.py --add                  # write new questions
"""
import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_QA = PROJECT_ROOT / "data" / "eval" / "golden_v2.json"


def load_data(path: Path):
    """Return (document, items); the document keeps a golden set's top-level wrapper."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return data, (data.get("items", []) if isinstance(data, dict) else data)


def save_data(path: Path, data) -> None:
    """Write atomically so an interrupted save never corrupts the QA file."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def needs_review(item: dict, review_all: bool) -> bool:
    return review_all or not (
        item.get("source_review_status") == "reviewed"
        and item.get("reviewed_by")
        and (item.get("sources") or item.get("source") or item.get("source_reviewed"))
    )


def location(doc) -> dict:
    meta = getattr(doc, "metadata", {}) or {}
    loc: dict = {"file": meta.get("source") or meta.get("source_file") or "unknown"}
    for key in ("page", "slide"):
        if meta.get(key) not in (None, ""):
            loc[key] = meta[key]
    return loc


def apply_choice(item: dict, choice: str, candidates: list, manual: str = "",
                 sources_style: bool = False) -> bool:
    """Update `item` for a reviewer's choice. Returns False if the choice is invalid.

    `sources_style` writes the golden-set `sources: [{file, page}]` shape instead
    of the legacy `source` / `page` keys.
    """
    choice = choice.strip().lower()
    if choice.isdigit() and 1 <= int(choice) <= len(candidates):
        loc = location(candidates[int(choice) - 1])
        for key in ("source", "page", "slide", "sources"):
            item.pop(key, None)
        if sources_style:
            item["sources"] = [{k: loc[k] for k in ("file", "page", "slide") if k in loc}]
        else:
            item["source"] = loc["file"]
            for key in ("page", "slide"):
                if key in loc:
                    item[key] = loc[key]
        item["source_reviewed"] = True
        return True
    if choice == "n":
        # Retrieval missed it; clear any earlier label so the rejected source
        # cannot be scored as relevant, then record the miss.
        for key in ("source", "page", "slide", "sources"):
            item.pop(key, None)
        item["source_reviewed"] = True
        item["retrieval_missed"] = True
        if sources_style:
            item["sources"] = []
        return True
    if choice == "m" and manual.strip():
        parts = manual.strip().rsplit("#", 1)
        entry: dict = {"file": parts[0].strip()}
        if len(parts) == 2 and parts[1].strip().isdigit():
            entry["page"] = int(parts[1])
        for key in ("source", "page", "slide", "sources"):
            item.pop(key, None)
        if sources_style:
            item["sources"] = [entry]
        else:
            item["source"] = entry["file"]
            if "page" in entry:
                item["page"] = entry["page"]
        item["source_reviewed"] = True
        return True
    return False


def _print_candidates(item: dict, candidates: list) -> None:
    print("\n" + "=" * 78)
    print(f"[{item.get('id')}] {item.get('question')}")
    print(textwrap.fill(f"Reference answer: {item.get('answer', '')}", 78, subsequent_indent="  "))
    for i, doc in enumerate(candidates, start=1):
        loc = location(doc)
        where = loc["file"] + (f" p.{loc['page']}" if "page" in loc else "") + \
            (f" slide {loc['slide']}" if "slide" in loc else "")
        snippet = " ".join((doc.page_content or "").split())[:300]
        print(f"\n  {i}. {where}\n" + textwrap.indent(textwrap.fill(snippet, 72), "     "))


def review(items: list, retrieve, path: Path, n_candidates: int, review_all: bool,
           sources_style: bool = False, reviewer: str = "", document=None) -> int:
    def save():
        if document is None:
            save_data(path, items)
        else:
            document["items"] = items
            save_data(path, document)

    reviewed = 0
    for item in items:
        if not needs_review(item, review_all):
            continue
        candidates = retrieve(item["question"], n_candidates)
        _print_candidates(item, candidates)
        while True:
            choice = input(f"\nPick 1-{len(candidates)}, n(one), m(anual), s(kip), q(uit): ").strip().lower()
            if choice == "q":
                save()
                return reviewed
            if choice == "s":
                break
            manual = input("Source file (optionally file.pdf#page): ") if choice == "m" else ""
            if apply_choice(item, choice, candidates, manual, sources_style):
                if reviewer:
                    item["reviewed_by"] = reviewer
                    item["source_review_status"] = "reviewed"
                else:
                    item["source_review_status"] = "reviewer_missing"
                reviewed += 1
                save()
                break
            print("Invalid choice.")
    return reviewed


def add_questions(items: list, save) -> None:
    next_id = 1 + max((int(str(i.get("id", "q0")).lstrip("q") or 0) for i in items
                       if str(i.get("id", "")).lstrip("q").isdigit()), default=0)
    print("Add questions (empty question to stop). Review their sources afterwards.")
    while (question := input("\nQuestion: ").strip()):
        answer = input("Reference answer: ").strip()
        items.append({"id": f"q{next_id}", "question": question, "answer": answer})
        next_id += 1
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qa", default=str(DEFAULT_QA))
    parser.add_argument("--candidates", type=int, default=3, help="passages to show per question (max 9)")
    parser.add_argument("--all", action="store_true", help="re-review items that already have a source")
    parser.add_argument("--add", action="store_true", help="add new questions before reviewing")
    parser.add_argument("--reviewer", default="", help="name recorded in each labelled item")
    args = parser.parse_args()
    if not args.reviewer.strip():
        parser.error("--reviewer is required to record source labels")

    path = Path(args.qa)
    data, items = load_data(path)
    golden = isinstance(data, dict)

    def save():
        save_data(path, data)

    if args.add:
        add_questions(items, save)

    from vet_ai_tutor.config import VECTOR_PATH
    from vet_ai_tutor.core import Tutor
    tutor = Tutor(llm=None, vector_path=VECTOR_PATH)  # retrieval only
    if tutor.db is None:
        raise SystemExit("Vectorstore not loaded. Build the index first (scripts/rebuild_vectorstore.py).")
    if tutor.index_warning:
        print(f"WARNING: {tutor.index_warning}")

    pending = sum(needs_review(i, args.all) for i in items)
    print(f"{pending} of {len(items)} questions need a source.")
    done = review(items, tutor.retrieve, path, min(max(args.candidates, 1), 9), args.all,
                  sources_style=golden, reviewer=args.reviewer, document=data if golden else None)
    with_source = sum(1 for i in items if i.get("sources") or i.get("source"))
    print(f"\nReviewed {done} question(s) this session; {with_source}/{len(items)} now have a source. Saved {path}.")


if __name__ == "__main__":
    main()
