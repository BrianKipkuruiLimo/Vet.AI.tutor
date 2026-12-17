"""Fast, deterministic answer-quality checks (no LLM judge).

Cheap enough to run on every benchmark, even on a laptop CPU:

- citations:   does the answer cite passages, and only ones that were retrieved?
- not_found:   did the tutor decline ("Not found in my knowledge base.")?
- key_terms:   share of the reference answer's content words in the answer
- grounding:   share of the answer's content words found in the retrieved
               passages. Low grounding means the model added terms its
               sources don't contain, a cheap hallucination signal. The
               question is deliberately excluded so wording alone cannot
               "ground" an invented drug or claim.
- unsupported_numbers: numeric claims in the answer that no passage contains.

For LLM-judged metrics (RAGAS faithfulness etc.) see scripts/benchmark.py --ragas.
"""
import html
import re
import unicodedata
from typing import Iterable, List, Optional
from urllib.parse import unquote

NOT_FOUND = "not found in my knowledge base"

_CITATION_RE = re.compile(r"\[\s*s\s*(\d+)\s*\]", re.IGNORECASE)
_CITATION_LIKE_RE = re.compile(r"\[\s*s\s*\d+[^\]]*(?:\]|$)", re.IGNORECASE)
_INVISIBLE_CONTROL_RE = re.compile(r"[\u200b\ufeff\u202a-\u202e\u2066-\u2069]")
_WORD_RE = re.compile(r"[a-z][a-z0-9-]+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_DOSE_RE = re.compile(
    r"(?<!\w)(\d+(?:\.\d+)?)\s*(mg(?:\s*/\s*(?:kg|lb))?(?:\s*/\s*day)?|"
    r"mcg(?:\s*/\s*(?:kg|lb))?(?:\s*/\s*day)?|g(?:\s*/\s*kg)?|"
    r"ml(?:\s*/\s*kg)?|iu|units?)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "about", "after", "also", "although", "among", "and", "any", "are", "because", "been",
    "before", "being", "between", "both", "but", "can", "cause", "caused", "causes", "could",
    "does", "due", "during", "each", "either", "etc", "for", "from", "has", "have", "having",
    "how", "however", "include", "includes", "including", "into", "its", "may", "more", "most",
    "much", "must", "not", "often", "only", "other", "over", "should", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "thus", "under", "until", "usually", "very", "was", "were", "what", "when", "where", "which",
    "while", "who", "will", "with", "within", "without", "would", "you", "your",
}


def content_words(text: str) -> set:
    """Lowercase content words (3+ letters, no stopwords, no citation markers)."""
    text = _CITATION_RE.sub(" ", (text or "").lower())
    return {w for w in _WORD_RE.findall(text) if len(w) > 2 and w not in _STOPWORDS}


def normalize_untrusted_text(text: str) -> str:
    """Decode common text encodings before checking prompt delimiters/citations."""
    decoded = unicodedata.normalize("NFKC", html.unescape(unquote(text or "")))
    return _INVISIBLE_CONTROL_RE.sub("", decoded)


_CONTEXT_TAG_RE = re.compile(r"</?\s*(?:context|question)\s*/?>", re.IGNORECASE)
_LABEL_RE = re.compile(r"\[\s*s\d+\s*\]", re.IGNORECASE)


def neutralize_prompt_text(text: str) -> str:
    """Make untrusted text (a passage or the user's question) safe to place in a prompt.

    Decodes encodings that could hide delimiters, removes anything that could
    open or close the prompt's <context>/<question> blocks, and disarms
    citation labels so they cannot pose as real sources.
    """
    text = normalize_untrusted_text(text)
    text = _CONTEXT_TAG_RE.sub("", text)
    return _LABEL_RE.sub("[S?]", text)


# A finished sentence: terminal punctuation (optionally closed by quotes or
# brackets) followed by whitespace, or a line break. Matches the splitting
# that live_answer_is_supported() uses, so a streamed prefix of complete
# sentences is checked exactly as the same sentences in a full answer.
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*\s+|\n+")


def complete_sentences_end(text: str) -> int:
    """Index just past the last complete sentence in `text` (0 if none yet)."""
    end = 0
    for match in _SENTENCE_END_RE.finditer(text or ""):
        end = match.end()
    return end


_LIST_MARKER_END_RE = re.compile(r"(?:^|\s)\d{1,2}\.\s*$")
_TRAILING_PUNCT_RE = re.compile(r"^(.*?)([.!?][\"')\]]*)?(\s*)$", re.DOTALL)
ATTACH_MIN_SHARE = 0.5   # share of a sentence's content words one passage must contain
ATTACH_MIN_WORDS = 3


def _attach_one(sentence: str, passage_words: List[set]) -> str:
    if (_CITATION_RE.search(normalize_untrusted_text(sentence)) or is_not_found(sentence)
            or _LIST_MARKER_END_RE.search(sentence) or not passage_words):
        return sentence
    words = content_words(sentence)
    if len(words) < ATTACH_MIN_WORDS:
        return sentence
    best = max(range(len(passage_words)), key=lambda i: len(words & passage_words[i]))
    if len(words & passage_words[best]) / len(words) < ATTACH_MIN_SHARE:
        return sentence
    body, punct, space = _TRAILING_PUNCT_RE.match(sentence).groups()
    return f"{body.rstrip()} [S{best + 1}]{punct or ''}{space}"


def attach_citations(text: str, passages: Iterable[str]) -> str:
    """Cite the supporting passage on sentences the model left uncited.

    Small models often drop [S#] markers. A sentence without one gets the
    passage that contains at least half of its content words. This only adds
    a pointer: live_answer_is_supported() still checks drugs and doses against
    the cited passage, so attaching cannot make an unsupported claim pass.
    """
    passage_words = [content_words(p) for p in passages]
    out, start = [], 0
    for match in _SENTENCE_END_RE.finditer(text or ""):
        out.append(_attach_one(text[start:match.end()], passage_words))
        start = match.end()
    if start < len(text or ""):
        out.append(_attach_one(text[start:], passage_words))
    return "".join(out)


# ---------------------------------------------------------------------------
# Explainability: verbatim copying and plain language
# ---------------------------------------------------------------------------
_PLAIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
COPY_SPAN_WORDS = 8          # an 8-word run found in a passage counts as copied
VERBATIM_SHARE_LIMIT = 0.5   # more than half the answer copied = a verbatim extract


def _words(text: str) -> List[str]:
    return [w.lower() for w in _PLAIN_WORD_RE.findall(_CITATION_RE.sub(" ", text or ""))]


def copy_stats(answer: str, passages: Iterable[str], n: int = COPY_SPAN_WORDS) -> dict:
    """How much of the answer is lifted word-for-word from the passages.

    `verbatim_share` = share of answer words inside an n-word run that also
    appears in a passage; `longest_copied_words` = the longest such run.
    """
    words = _words(answer)
    if len(words) < n:
        return {"verbatim_share": 0.0, "longest_copied_words": 0}
    grams = set()
    for passage in passages:
        pw = _words(passage)
        grams.update(tuple(pw[i:i + n]) for i in range(len(pw) - n + 1))
    covered = [False] * len(words)
    longest = run = 0
    for i in range(len(words) - n + 1):
        if tuple(words[i:i + n]) in grams:
            for j in range(i, i + n):
                covered[j] = True
            run = run + 1 if run else n
            longest = max(longest, run)
        else:
            run = 0
    return {"verbatim_share": round(sum(covered) / len(words), 4), "longest_copied_words": longest}


def _syllables(word: str) -> int:
    groups = re.findall(r"[aeiouy]+", word.lower())
    count = len(groups) - (1 if word.lower().endswith("e") and len(groups) > 1 else 0)
    return max(1, count)


def reading_ease(text: str) -> Optional[float]:
    """Flesch reading ease (higher = plainer; 60+ is plain English, under 30 is academic)."""
    words = _words(text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", _CITATION_RE.sub(" ", text or "")) if s.strip()]
    if not words or not sentences:
        return None
    syllables = sum(_syllables(w) for w in words)
    return round(206.835 - 1.015 * len(words) / len(sentences) - 84.6 * syllables / len(words), 1)


def _technical_terms(text: str) -> set:
    """Content words that look like technical terms (drug, pathogen, disease names)."""
    return {w for w in content_words(text) if len(w) >= 8 or any(c.isdigit() for c in w)}


def is_not_found(answer: str) -> bool:
    return NOT_FOUND in (answer or "").lower()


# "Not found in my knowledge base." as a whole sentence, bracketed or quoted.
_NOT_FOUND_SENTENCE_RE = re.compile(
    r"[\[(\"'*:\-\s]*not found in my knowledge base\s*\.?\s*[\])\"'*]*", re.IGNORECASE)
_DANGLING_TAIL_RE = re.compile(r"[^.!?\]\n]*$")
_LIST_MARKER_TAIL_RE = re.compile(r"(?:^|\s)(?:\d{1,2}[.)]|[-*•])\s*[:\-]?\s*$")


def is_not_found_sentence(text: str) -> bool:
    """True when `text` is nothing but the "Not found" sentence."""
    return bool(_NOT_FOUND_SENTENCE_RE.fullmatch((text or "").strip()))


def trim_dangling(text: str) -> str:
    """Drop an unfinished tail: words after the last sentence end, or a bare list number."""
    text = (text or "").rstrip()
    while True:
        trimmed = _LIST_MARKER_TAIL_RE.sub("", _DANGLING_TAIL_RE.sub("", text)).rstrip(" \t:-")
        if trimmed == text:
            return text
        text = trimmed.rstrip()


def drop_not_found_tail(answer: str) -> str:
    """Remove a "Not found" that follows a real, cited answer, with its unfinished sentence.

    Small models often append it after answering ("1. ... [S1] 2. ... [S1]
    3. Not found in my knowledge base." or "...so the answer is Not found
    ..."), which made a good answer count as a decline and could leave "3."
    or "the answer is" dangling. An answer that starts with it, or has no
    cited content before it, is a real decline and is left unchanged.
    """
    text = answer or ""
    match = re.search(r"not found in my knowledge base", text, re.IGNORECASE)
    if match is None:
        return text
    before = trim_dangling(text[:match.start()])
    after = _NOT_FOUND_SENTENCE_RE.sub(" ", text[match.start():]).strip()
    rest = (before + ("\n" + after if after else "")).strip()
    if before and cited_passages(before) and len(content_words(before)) >= 3:
        return rest
    return text


def cited_passages(answer: str) -> List[int]:
    return sorted({int(n) for n in _CITATION_RE.findall(normalize_untrusted_text(answer))})


def live_answer_is_supported(question: str, answer: str, passages: Iterable[str]) -> bool:
    """Reject fabricated citations and dose claims lacking cited passage support."""
    passages = list(passages)
    normalized_answer = normalize_untrusted_text(answer)
    if len(_CITATION_LIKE_RE.findall(normalized_answer)) != len(_CITATION_RE.findall(normalized_answer)):
        return False
    if any(not 1 <= citation <= len(passages) for citation in cited_passages(answer)):
        return False

    drug_match = re.search(
        r"\b(?:dose|dosage)\s+(?:of|for)\s+([a-z][a-z0-9-]+)"
        r"|\b(?:dose|dosage)\s+(?:does|should|can|would)\s+([a-z][a-z0-9-]+)"
        r"|\b([a-z][a-z0-9-]+)\s+(?:dose|dosage)\b"
        r"|\b(?:drug|medication|medicine|antibiotic|anthelmintic|antiparasitic)"
        r"\s+(?:called\s+)?([a-z][a-z0-9-]+)"
        r"|\b([a-z][a-z0-9-]+)\s+(?:is\s+)?(?:used|prescribed|administered)\b",
        question,
        re.IGNORECASE,
    )
    asked_drug = next((group.lower() for group in drug_match.groups() if group), None) if drug_match else None

    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer or "")
    for sentence in sentences:
        if asked_drug and asked_drug in sentence.lower():
            citations = cited_passages(sentence)
            if not citations or not any(
                asked_drug in passages[citation - 1].lower() for citation in citations
            ):
                return False
        doses = [(number, re.sub(r"\s+", "", unit).lower()) for number, unit in _DOSE_RE.findall(sentence)]
        if not doses:
            continue
        citations = cited_passages(sentence)
        if not citations:
            return False
        supported = False
        for citation in citations:
            passage_sentences = re.split(r"(?<=[.!?])\s+|\n+", passages[citation - 1])
            for passage_sentence in passage_sentences:
                passage_doses = [
                    (number, re.sub(r"\s+", "", unit).lower())
                    for number, unit in _DOSE_RE.findall(passage_sentence)
                ]
                if all(dose in passage_doses for dose in doses) and (
                    asked_drug is None or asked_drug in passage_sentence.lower()
                ):
                    supported = True
                    break
            if supported:
                break
        if not supported:
            return False
    return True


def _numbers(text: str) -> set:
    """Numeric tokens in `text`, ignoring citation labels such as [S2]."""
    text = _CITATION_RE.sub(" ", text or "")
    return set(_NUMBER_RE.findall(text))


def check_answer(question: str, answer: str, expected: str, passages: Iterable[str]) -> dict:
    """Run all checks for one answer; `passages` are the retrieved texts in [S#] order."""
    passages = list(passages)
    cited = cited_passages(answer)
    invalid = [n for n in cited if not 1 <= n <= len(passages)]
    answer_words = content_words(answer)
    expected_words = content_words(expected)
    # Ground only in retrieved evidence. Including the question would let an
    # invented drug named in the question appear "supported".
    support = set().union(*(content_words(p) for p in passages)) if passages else set()
    passage_numbers = set().union(*(_numbers(p) for p in passages)) if passages else set()
    not_found = is_not_found(answer)
    unsupported_numbers = [] if not_found else sorted(_numbers(answer) - passage_numbers)
    return {
        "not_found": not_found,
        "has_citation": bool(cited),
        "cited": cited,
        "invalid_citations": invalid,
        "key_term_recall": round(len(answer_words & expected_words) / len(expected_words), 4)
        if expected_words else None,
        # A declined answer has nothing to ground.
        "grounding": round(len(answer_words & support) / len(answer_words), 4)
        if answer_words and not not_found else None,
        "unsupported_terms": sorted(answer_words - support)[:15] if not not_found else [],
        "unsupported_numbers": unsupported_numbers,
        # Grounding of technical terms only: a plain-language paraphrase uses
        # everyday words the passages lack, which the overall grounding score
        # counts against it; invented drugs and diseases are technical terms.
        "term_grounding": round(len(terms & support) / len(terms), 4)
        if (terms := _technical_terms(answer)) and not not_found else None,
        **({"verbatim_share": None, "longest_copied_words": None} if not_found
           else copy_stats(answer, passages)),
        "reading_ease": None if not_found else reading_ease(answer),
    }


def summarize_checks(checks: List[dict]) -> dict:
    """Aggregate check_answer() results into benchmark summary numbers."""
    n = len(checks)
    answered = [c for c in checks if not c["not_found"]]

    def mean(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 4) if values else None

    return {
        "questions": n,
        "not_found_rate": round(sum(c["not_found"] for c in checks) / n, 4) if n else None,
        "citation_rate": round(sum(c["has_citation"] for c in answered) / len(answered), 4) if answered else None,
        "answers_with_invalid_citations": sum(1 for c in checks if c["invalid_citations"]),
        "mean_key_term_recall": mean(c["key_term_recall"] for c in checks),
        "mean_grounding": mean(c["grounding"] for c in answered),
        "mean_term_grounding": mean(c.get("term_grounding") for c in answered),
        "mean_verbatim_share": mean(c.get("verbatim_share") for c in answered),
        "verbatim_answers": sum(1 for c in answered
                                if (c.get("verbatim_share") or 0) > VERBATIM_SHARE_LIMIT),
        "mean_reading_ease": mean(c.get("reading_ease") for c in answered),
    }
