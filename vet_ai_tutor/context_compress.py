"""Shrink retrieved passages to the part that answers the question.

Reading the prompt is most of the answer time on a CPU (about 20 tokens/s for
qwen3:1.7b), so every passage token sent to the model costs time. Each passage
is cut to the run of consecutive lines/sentences that best matches the
question, within a shared token budget. A run is kept whole and in order, so a
list under a matching heading ("three groups:" then the bullets) survives, and
a sentence holding a dose is never cut in half.

Pure Python and deterministic: no model call, a few milliseconds per question.
"""
import re
from typing import List

from vet_ai_tutor.answer_checks import content_words

# One unit = a line, or a sentence within a line.
_UNIT_RE = re.compile(r"[^\n]*?(?:[.!?](?=\s)|\n|$)")
_ELLIPSIS = "…"
_STEM = 5  # words match on their first 5 letters ("vaccinate" ~ "vaccination")


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English text)."""
    return (len(text) + 3) // 4


def _stems(text: str) -> set:
    return {w[:_STEM] for w in content_words(text)}


def _units(text: str) -> List[tuple]:
    """Spans (start, end) of the non-empty lines/sentences of `text`."""
    spans = []
    for m in _UNIT_RE.finditer(text):
        if m.group().strip():
            spans.append((m.start(), m.end()))
    return spans


def _best_window(text: str, spans: List[tuple], question: set, budget: int) -> tuple:
    """The consecutive run of units that covers most question words within `budget` tokens."""
    unit_stems = [_stems(text[s:e]) & question for s, e in spans]
    best, best_score = (0, 0), (-1.0, 0, 0)
    for i in range(len(spans)):
        covered: set = set()
        hits = 0
        for j in range(i, len(spans)):
            if j > i and estimate_tokens(text[spans[i][0]:spans[j][1]]) > budget:
                break
            covered |= unit_stems[j]
            hits += len(unit_stems[j])
            # Distinct question words first, then repeated matches. On a tie, start
            # at the match and run forward as far as the budget allows: what
            # follows a matching heading ("three groups:") is usually its list.
            score = (len(covered) + 0.1 * hits, i, j)
            if score > best_score:
                best, best_score = (i, j), score
    return best


def compress_passage(question: str, text: str, budget: int) -> str:
    """Return the part of `text` that best answers `question`, about `budget` tokens."""
    text = (text or "").strip()
    if budget <= 0 or estimate_tokens(text) <= budget:
        return text
    spans = _units(text)
    if not spans:
        return text
    q = _stems(question)
    i, j = _best_window(text, spans, q, budget)
    start, end = spans[i][0], spans[j][1]
    piece = text[start:end].strip()
    if estimate_tokens(piece) > budget * 3 // 2:
        # A single unit far over budget: cut at a word boundary, never mid-number.
        cut = piece[: budget * 4].rsplit(" ", 1)[0]
        piece, end = cut, start + len(cut)
    if start > 0:
        piece = f"{_ELLIPSIS} {piece}"
    if end < len(text) and text[end:].strip():
        piece = f"{piece} {_ELLIPSIS}"
    return piece


def best_unit(question: str, texts: List[str], max_chars: int = 300) -> tuple:
    """The single line/sentence that best matches `question`, as (passage index, text).

    Shown to the user as evidence while the model writes. Returns (None, "")
    when nothing shares at least two words with the question.
    """
    q = _stems(question)
    best, best_score = (None, ""), 1
    for idx, text in enumerate(texts):
        text = text or ""
        for s, e in _units(text):
            unit = " ".join(text[s:e].split())
            score = len(_stems(unit) & q)
            if score > best_score and len(unit) >= 20:
                best, best_score = (idx, unit), score
    idx, unit = best
    if len(unit) > max_chars:
        unit = unit[:max_chars].rsplit(" ", 1)[0] + f" {_ELLIPSIS}"
    return idx, unit


def _rank_weight(rank: int) -> float:
    """Share weight by retrieval rank: [S1] is the best match, so it keeps most."""
    return 1.0 / (rank + 1.5)


def compress_passages(question: str, texts: List[str], total_budget: int) -> List[str]:
    """Compress every passage, sharing `total_budget` tokens between them.

    Shares follow retrieval rank (about 49/30/21% for three passages), and a
    passage shorter than its share gives the rest to the others, so the budget
    is spent where there is text to keep. A budget of 0 keeps all text.
    """
    if total_budget <= 0 or not texts:
        return [(t or "").strip() for t in texts]
    sizes = [estimate_tokens((t or "").strip()) for t in texts]
    budgets = [0] * len(texts)
    remaining, open_idx = total_budget, list(range(len(texts)))
    while open_idx:
        weight = sum(_rank_weight(i) for i in open_idx)
        share = {i: int(remaining * _rank_weight(i) / weight) for i in open_idx}
        small = [i for i in open_idx if sizes[i] <= share[i]]
        if not small:
            for i in open_idx:
                budgets[i] = share[i]
            break
        for i in small:
            budgets[i] = sizes[i]
            remaining -= sizes[i]
        open_idx = [i for i in open_idx if i not in small]
    return [compress_passage(question, t, b) for t, b in zip(texts, budgets, strict=True)]
