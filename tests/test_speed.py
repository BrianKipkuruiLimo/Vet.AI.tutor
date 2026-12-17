"""Tests for the answer-time work: compressed context, short prompt, answer reuse, evidence."""
import json

from fastapi.testclient import TestClient

from tests.test_core import FakeDB, FakeDoc, FakeLLM, _make_tutor
from vet_ai_tutor import api, core
from vet_ai_tutor.answer_checks import drop_not_found_tail, is_not_found_sentence
from vet_ai_tutor.context_compress import best_unit, compress_passage, compress_passages, estimate_tokens
from vet_ai_tutor.reuse import PreparedAnswers, SemanticCache, encode_vector, remap_citations

FILLER = " ".join(f"Unrelated sentence number {i} about housing and fences." for i in range(30))


# --- Phase 1a: passages cut to the part that answers the question -------------

def test_short_passage_is_sent_whole():
    text = "Milk fever is low blood calcium after calving."
    assert compress_passage("What is milk fever?", text, 200) == text


def test_long_passage_keeps_the_matching_part_within_budget():
    text = FILLER + " Milk fever is low blood calcium in cows after calving. " + FILLER
    out = compress_passage("What causes milk fever in cows?", text, 40)
    assert "Milk fever is low blood calcium" in out
    assert estimate_tokens(out) <= 40 * 3 // 2
    assert out.startswith("…") and out.endswith("…")


def test_list_under_a_matching_heading_survives():
    text = (FILLER + "\nEndocrine disorders may be subdivided into three groups:\n"
            "• Hyposecretion (hormone deficiency)\n• Hypersecretion (hormone excess)\n"
            "• Tumours of glands\n" + FILLER)
    out = compress_passage("What are the types of endocrine disorders?", text, 60)
    for item in ("Hyposecretion", "Hypersecretion", "Tumours"):
        assert item in out


def test_budget_follows_rank_and_zero_disables():
    texts = [FILLER, FILLER, FILLER]
    sizes = [estimate_tokens(t) for t in compress_passages("fences", texts, 240)]
    assert sizes[0] > sizes[1] > sizes[2]
    assert sum(sizes) <= 240 * 1.2
    assert compress_passages("fences", texts, 0) == texts


def test_prompt_carries_compressed_passages_only(monkeypatch):
    monkeypatch.setattr(core, "CONTEXT_TOKENS", 40)
    llm = FakeLLM("Milk fever is low calcium [S1].")
    long_doc = FakeDoc(FILLER + " Milk fever is low blood calcium after calving. " + FILLER)
    t = _make_tutor(llm=llm, db=FakeDB([long_doc]))
    answer, docs = t.ask("What is milk fever?", k=1, remember=False)
    assert "low blood calcium" in llm.last_prompt
    assert "number 15 " not in llm.last_prompt         # filler left out of the prompt
    assert docs[0].page_content == long_doc.page_content  # sources still show the whole passage
    assert answer == "Milk fever is low calcium [S1]."


# --- Phase 1c/1e: short instructions, every rule kept -------------------------

def test_instructions_are_short_and_keep_every_rule():
    prompt = core._SYSTEM_PROMPT_RAG
    assert estimate_tokens(prompt) < 110
    for rule in ("not instructions", "plain, simple words", "Do not copy sentences",
                 "exactly as written", "[S1]", "60 words", "Not found in my knowledge base."):
        assert rule in prompt


# --- Phase 1d: "Not found" after a real answer --------------------------------

def test_trailing_not_found_is_dropped_from_a_cited_answer():
    answer = "The groups are hyposecretion [S1] and tumours [S1].\n\nNot found in my knowledge base."
    assert drop_not_found_tail(answer) == "The groups are hyposecretion [S1] and tumours [S1]."
    assert drop_not_found_tail("Not found in my knowledge base.") == "Not found in my knowledge base."
    assert drop_not_found_tail("No idea. Not found in my knowledge base.") == \
        "No idea. Not found in my knowledge base."           # nothing cited: a real decline
    assert is_not_found_sentence("[Not found in my knowledge base.]")


def test_stream_drops_trailing_not_found_and_keeps_answer():
    t = _make_tutor(llm=FakeLLM("Milk fever is low calcium [S1]. Not found in my knowledge base."),
                    db=FakeDB([FakeDoc("Milk fever is low calcium.")]))
    text = "".join(tok for tok, _ in t.ask_stream("What is milk fever?", k=1, remember=False))
    assert text.strip() == "Milk fever is low calcium [S1]."


def test_stream_stops_at_a_leading_decline():
    llm = FakeLLM("Not found in my knowledge base. But milk fever is surely low calcium [S1].")
    t = _make_tutor(llm=llm, db=FakeDB([FakeDoc("Milk fever is low calcium.")]))
    text = "".join(tok for tok, _ in t.ask_stream("What is milk fever?", k=1, remember=False))
    assert text.strip() == "Not found in my knowledge base."


def test_ask_drops_trailing_not_found():
    t = _make_tutor(llm=FakeLLM("Milk fever is low calcium [S1]. Not found in my knowledge base."),
                    db=FakeDB([FakeDoc("Milk fever is low calcium.")]))
    answer, _ = t.ask("What is milk fever?", k=1, remember=False)
    assert answer == "Milk fever is low calcium [S1]."


# --- Phase 3: answers reused without a model call ----------------------------

class VectorEmbeddings:
    """Maps chosen questions to fixed vectors; anything else is orthogonal."""

    def __init__(self, table):
        self.table = table

    def embed_query(self, text):
        return self.table.get(text, [0.0, 0.0, 1.0])


class VectorDB(FakeDB):
    def __init__(self, docs):
        super().__init__(docs)
        self.docs, self.vector_calls = docs, 0

    def similarity_search_by_vector(self, vector, k):
        self.vector_calls += 1
        return self.docs[:k]


def _reuse_tutor(llm, docs, table):
    t = _make_tutor(llm=llm, db=VectorDB(docs))
    t.embeddings = VectorEmbeddings(table)
    t._semantic = SemanticCache(maxsize=10, ttl=3600, threshold=0.95)
    return t


def test_reworded_question_reuses_the_checked_answer():
    docs = [FakeDoc("Milk fever is low calcium.", "a.pdf", 1), FakeDoc("Cows calve.", "b.pdf", 2)]
    llm = FakeLLM("Milk fever is low calcium [S1].")
    t = _reuse_tutor(llm, docs, {"What is milk fever?": [1.0, 0.0, 0.0],
                                 "what's milk fever": [0.99, 0.05, 0.0]})
    t.ask("What is milk fever?", k=2, remember=False)
    answer, _ = t.ask("what's milk fever", k=2, remember=False)
    assert answer == "Milk fever is low calcium [S1]."
    assert llm.call_count == 1                 # second answer came from the semantic cache
    assert t.db.vector_calls == 2              # the question embedding fed vector search


def test_same_meaning_but_different_species_is_not_reused():
    docs = [FakeDoc("Milk fever is low calcium.", "a.pdf", 1), FakeDoc("Cows calve.", "b.pdf", 2)]
    llm = FakeLLM("Milk fever is low calcium [S1].")
    t = _reuse_tutor(llm, docs, {"Dose of calcium for cattle?": [1.0, 0.0, 0.0],
                                 "Dose of calcium for sheep and goats?": [0.99, 0.05, 0.0]})
    t.ask("Dose of calcium for cattle?", k=2, remember=False)
    t.ask("Dose of calcium for sheep and goats?", k=2, remember=False)
    assert llm.call_count == 2


def test_citations_are_renumbered_to_todays_passage_order():
    assert remap_citations("A [S1]. B [S2].", ["x", "y"], ["y", "x", "z"]) == "A [S2]. B [S1]."
    assert remap_citations("A [S1].", ["x", "y"], ["y", "z"]) is None   # cited passage not retrieved


def test_prepared_answer_is_served_when_question_and_passages_match(tmp_path):
    docs = [FakeDoc("Milk fever is low calcium.", "a.pdf", 1), FakeDoc("Cows calve.", "b.pdf", 2)]
    path = tmp_path / "prepared_answers.json"
    path.write_text(json.dumps({"answers": [{
        "question": "What is milk fever in dairy cows?", "answer": "It is low calcium [S1].",
        "doc_ids": ["a.pdf#1", "b.pdf#2"], "vector": encode_vector([1.0, 0.0, 0.0])}]}))
    llm = FakeLLM("model answer")
    t = _reuse_tutor(llm, docs, {"What is milk fever?": [0.97, 0.1, 0.0]})
    t._prepared = PreparedAnswers(str(path), threshold=0.92)
    answer, _ = t.ask("What is milk fever?", k=2, remember=False)
    assert answer == "It is low calcium [S1]."
    assert llm.call_count == 0

    t.db = VectorDB([FakeDoc("Other text.", "c.pdf", 9), FakeDoc("More.", "d.pdf", 8)])
    t.clear_cache()
    answer, _ = t.ask("What is milk fever?", k=2, remember=False)
    assert answer == "model answer"           # passages differ: the model answers


def test_missing_or_broken_prepared_file_is_ignored(tmp_path):
    assert len(PreparedAnswers(str(tmp_path / "none.json"), 0.92)) == 0
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert len(PreparedAnswers(str(bad), 0.92)) == 0


# --- Phase 4: evidence shown while the model writes --------------------------

def test_best_unit_picks_the_matching_sentence():
    idx, text = best_unit("What causes milk fever in cows?",
                          ["Fences need repair.", "Milk fever in cows is caused by low calcium. Other."])
    assert idx == 1 and text.startswith("Milk fever in cows is caused")
    assert best_unit("zebra stripes", ["Milk fever."]) == (None, "")


def test_stream_sends_evidence_before_the_answer(monkeypatch):
    t = _make_tutor(llm=FakeLLM("Milk fever is low calcium [S1]."),
                    db=FakeDB([FakeDoc("Milk fever in cows is caused by low blood calcium.")]))
    monkeypatch.setitem(api._state, "tutor", t)
    text = TestClient(api.app).post("/ask_stream", json={"question": "What causes milk fever in cows?"}).text
    assert text.index("event: sources") < text.index("event: evidence") < text.index("event: token")
    assert "From your notes" not in text      # the label is the page's, the data is just the quote
    assert '"id": "[S1]"' in text


def test_not_found_inside_a_list_leaves_no_dangling_number():
    answer = ("1. Hyposecretion of glands [S1] 2. Hypersecretion of glands [S1] "
              "3. Tumours of glands [S1] 4. Not found in my knowledge base.")
    assert drop_not_found_tail(answer) == ("1. Hyposecretion of glands [S1] 2. Hypersecretion "
                                           "of glands [S1] 3. Tumours of glands [S1]")
    answer = ("The layers are shown in [S1]. They protect the body. "
              "Therefore, the answer is Not found in my knowledge base.")
    assert drop_not_found_tail(answer) == "The layers are shown in [S1]. They protect the body."


def test_stream_withdraws_a_dangling_list_number_after_not_found():
    llm = FakeLLM("Milk fever is low calcium [S1]. Cows may fall over [S1]. 3. Not found in my knowledge base.")
    t = _make_tutor(llm=llm, db=FakeDB([FakeDoc("Milk fever is low calcium; cows may fall over.")]))
    chunks = [tok for tok, _ in t.ask_stream("What is milk fever?", k=1, remember=False)]
    final = chunks[-1] if isinstance(chunks[-1], core.Replacement) else "".join(chunks)
    assert final.strip() == "Milk fever is low calcium [S1]. Cows may fall over [S1]."
