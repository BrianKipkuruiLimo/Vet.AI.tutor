"""Answer a question without a model call when a safe earlier answer exists.

Two sources, both keyed on the question's embedding (computed once per
question for vector search anyway, so the lookup is nearly free):

- SemanticCache: answers given earlier in this run, reused for a reworded
  question ("what is milk fever" / "what's milk fever?").
- PreparedAnswers: answers prepared offline by scripts/prepare_answers.py.

A stored answer is reused only when all of these hold, so a different
question is never answered with the wrong text:

1. the embeddings are close (cosine >= threshold);
2. the questions use the same content words, at most one word apart, and
   never differ by a number (cattle/sheep or 5/10 mg are different questions);
3. every passage the stored answer cites was retrieved again now, and at
   least two retrieved passages match; its [S#] numbers are renumbered to
   today's order.

The caller still runs the live safety checks on the reused answer.
"""
import base64
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from typing import List, Optional

import numpy as np

from vet_ai_tutor.answer_checks import content_words

logger = logging.getLogger(__name__)

_CITE_RE = re.compile(r"\[\s*[sS]\s*(\d+)\s*\]")
_STEM = 5


def doc_id(doc) -> str:
    """Stable identity of a retrieved passage: source#chunk, else a hash of its text."""
    meta = getattr(doc, "metadata", {}) or {}
    source = meta.get("source") or meta.get("source_file")
    chunk = meta.get("chunk") if "chunk" in meta else meta.get("chunk_index")
    if source is not None and chunk is not None:
        return f"{source}#{chunk}"
    text = (getattr(doc, "page_content", "") or "").strip()
    return "sha1:" + hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()


def question_stems(question: str) -> frozenset:
    return frozenset(w[:_STEM] for w in content_words(question))


def _unit(vec) -> Optional[np.ndarray]:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm else None


def _words_compatible(asked: frozenset, stored: frozenset, symmetric: bool) -> bool:
    """At most one content word apart, and never a differing number."""
    differ = (asked ^ stored) if symmetric else (asked - stored)
    return len(differ) <= 1 and not any(ch.isdigit() for w in differ for ch in w)


def remap_citations(answer: str, stored_ids: List[str], current_ids: List[str]) -> Optional[str]:
    """Renumber [S#] from the stored passage order to today's; None if a cited passage is missing."""
    position = {pid: i + 1 for i, pid in enumerate(current_ids)}
    for n in {int(m) for m in _CITE_RE.findall(answer)}:
        if n < 1 or n > len(stored_ids) or stored_ids[n - 1] not in position:
            return None
    return _CITE_RE.sub(lambda m: f"[S{position[stored_ids[int(m.group(1)) - 1]]}]", answer)


def _passages_match(stored_ids: List[str], current_ids: List[str]) -> bool:
    return len(set(stored_ids) & set(current_ids)) >= min(2, len(stored_ids), len(current_ids))


class SemanticCache:
    """Bounded in-memory cache of checked answers, matched by meaning."""

    def __init__(self, maxsize: int, ttl: int, threshold: float):
        self._entries: OrderedDict = OrderedDict()
        self._maxsize, self._ttl, self._threshold = maxsize, ttl, threshold
        self._lock = threading.Lock()
        self.hits = 0

    @property
    def enabled(self) -> bool:
        return self._maxsize > 0 and self._threshold < 1.0

    def put(self, question: str, vec, k: int, docs: List, answer: str) -> None:
        unit = _unit(vec)
        if not self.enabled or unit is None:
            return
        key = (question.strip().lower(), k)
        with self._lock:
            self._entries[key] = (unit, question_stems(question), [doc_id(d) for d in docs],
                                  answer, time.time())
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

    def get(self, question: str, vec, k: int, docs: List) -> Optional[str]:
        unit = _unit(vec)
        if not self.enabled or unit is None:
            return None
        stems, current = question_stems(question), [doc_id(d) for d in docs]
        now = time.time()
        with self._lock:
            best, best_sim = None, self._threshold
            for key, (evec, estems, eids, answer, ts) in list(self._entries.items()):
                if now - ts >= self._ttl:
                    del self._entries[key]
                    continue
                if key[1] != k or evec.shape != unit.shape:
                    continue
                sim = float(evec @ unit)
                if sim >= best_sim and _words_compatible(stems, estems, symmetric=True) \
                        and _passages_match(eids, current):
                    remapped = remap_citations(answer, eids, current)
                    if remapped is not None:
                        best, best_sim = (key, remapped), sim
            if best is None:
                return None
            self._entries.move_to_end(best[0])
            self.hits += 1
            return best[1]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class PreparedAnswers:
    """Answers prepared offline, loaded once from a JSON file (absent = none)."""

    def __init__(self, path: str, threshold: float):
        self.path, self._threshold = path, threshold
        self._loaded = False
        self._lock = threading.Lock()
        self._matrix: Optional[np.ndarray] = None
        self._entries: List[dict] = []
        self.hits = 0

    def _load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if self._threshold >= 1.0 or not self.path or not os.path.exists(self.path):
                return
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                entries, vectors = [], []
                for e in data.get("answers", []):
                    vec = _unit(np.frombuffer(base64.b64decode(e["vector"]), dtype=np.float32))
                    if vec is None or not e.get("answer") or not e.get("doc_ids"):
                        continue
                    entries.append({**e, "stems": question_stems(e["question"])})
                    vectors.append(vec)
                if vectors and len({v.shape for v in vectors}) == 1:
                    self._matrix, self._entries = np.vstack(vectors), entries
                logger.info("Prepared answers loaded: %d from %s", len(self._entries), self.path)
            except Exception as exc:  # a broken file must never stop the tutor
                logger.warning("Prepared answers not loaded from %s: %s", self.path, exc)

    def __len__(self) -> int:
        self._load()
        return len(self._entries)

    def get(self, question: str, vec, docs: List) -> Optional[str]:
        self._load()
        unit = _unit(vec)
        if self._matrix is None or unit is None or unit.shape[0] != self._matrix.shape[1]:
            return None
        sims = self._matrix @ unit
        stems, current = question_stems(question), [doc_id(d) for d in docs]
        for i in np.argsort(sims)[::-1][:5]:
            if sims[i] < self._threshold:
                break
            entry = self._entries[int(i)]
            # The asker's words must all appear in the prepared question (one may differ).
            if not _words_compatible(stems, entry["stems"], symmetric=False):
                continue
            if not _passages_match(entry["doc_ids"], current):
                continue
            remapped = remap_citations(entry["answer"], entry["doc_ids"], current)
            if remapped is not None:
                self.hits += 1
                return remapped
        return None


def encode_vector(vec) -> str:
    """Compact storage for an embedding in the prepared-answers file."""
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")
