# Vet AI Tutor — Project Knowledge & Analysis

> Internal reference document. Describes what the system is, how it is built, how
> data flows through it, the controls that keep it safe, and what the current
> evidence says about quality. Derived from a read of the source tree, on-disk
> artifacts, and the latest benchmark output — not from any marketing material.

Last reviewed: 2026-11-24 · Repository version: `pyproject.toml` → `2.1.0`

---

## 1. What this project is

Vet AI Tutor is a **local, retrieval-augmented study assistant for veterinary
students**. A student asks a question in a browser; the service searches a local
knowledge index built from reviewed course material; a locally hosted language
model writes a short answer grounded in the retrieved passages and cites them.

Two things are important to state plainly:

- This is **not** a veterinary model trained from scratch. There is no fine-tune,
  no custom weights. The "knowledge" is a searchable index of course documents,
  and the answer comes from a general-purpose local model (`qwen3:1.7b`) reading
  the retrieved text.
- The system is **grounded**, not guaranteed-correct. The retrieval step strongly
  influences answer quality, and the model can still misread or overstate a
  passage. Answers are meant to be checked against their citations.

Alongside the student chat, the project ships a **content-operations and release
workflow**: a developer dashboard, ingestion pipeline, evaluation harness, quiz
authoring tools, and a signed offline-update mechanism.

---

## 2. Architecture at a glance

```
┌──────────────┐   HTTP/SSE   ┌──────────────┐   retrieval   ┌──────────────────┐
│ static/      │ ───────────▶ │ vet_ai_tutor │ ────────────▶ │ Chroma index     │
│ chat.html    │ ◀─────────── │ .api (FastAPI)│ ◀──────────── │ (data/chroma_db) │
└──────────────┘              └──────┬───────┘               └──────────────────┘
                                     │ prompt
                                     ▼
                              ┌──────────────┐
                              │ Ollama        │
                              │ qwen3:1.7b    │
                              └──────────────┘
```

Two execution planes share one package:

| Plane | Entry point | Audience |
|-------|-------------|----------|
| **Student runtime** | `python -m vet_ai_tutor.api` (FastAPI on `127.0.0.1:8000`) | Student browser |
| **Developer console** | `streamlit run dev_dashboard.py` (port `8502`) | Maintainer |

Everything in the runtime plane is designed to work **offline** (`offline_only=True`
by default). The developer plane is where content is prepared, reviewed, indexed,
evaluated, and packaged.

---

## 3. Repository layout

```
vet-ai-tutor/
├── vet_ai_tutor/                 # importable application package
│   ├── config.py                 # typed settings (pydantic-settings, VET_* env)
│   ├── core.py                   # Tutor: retrieval, prompting, cache, sessions
│   ├── api.py                    # FastAPI app, middleware, endpoints
│   ├── embeddings.py             # Ollama embeddings + prefix handling + fallbacks
│   ├── llm_adapter.py            # Ollama chat client, streaming, timeouts
│   ├── observability.py          # logging, request IDs, timing, rolling metrics
│   ├── quiz.py                   # quiz generation/validation/bank
│   ├── answer_checks.py          # deterministic answer-quality checks
│   ├── signing.py                # Ed25519 keygen/sign/verify for patches
│   ├── ingestion/
│   │   ├── loaders.py            # PDF/DOCX/PPTX/CSV/TXT + OCR/legacy handling
│   │   ├── provenance.py         # metadata validation + domain whitelist
│   │   ├── rebuild.py            # full raw-notes → index rebuild
│   │   ├── indexer.py            # chunking, atomic build, backups, profile
│   │   ├── staging.py            # web/staged-record review + incremental ingest
│   │   └── embedding_cache.py    # content-hash embedding cache (CachedEmbeddings)
│   └── devtools/                 # dashboard back-end
│       ├── paths.py              # resolved workspace paths
│       ├── jobs.py               # background job runner (detached subprocesses)
│       ├── catalog.py            # source metadata catalog management
│       ├── status.py             # status/report snapshots
│       └── ui.py                 # Streamlit widgets, job panel
├── app_pages/                    # Streamlit pages (sources, index, staging, …)
├── scripts/                      # repeatable CLI workflows
├── static/chat.html              # student chat client (vanilla HTML/JS)
├── tests/                        # pytest suite (fakes, no live model needed)
├── data/                         # local artifacts (mostly gitignored)
├── archive/                      # generated reports (gitignored)
├── docs/                         # this document + progress report
├── dev_dashboard.py              # Streamlit entry point
└── scripts/start.sh              # one-command local launcher
```

---

## 4. The student question path

This is the code path that matters most for perceived quality. It is implemented
mainly in `core.py` (`Tutor`) with orchestration in `api.py`.

### 4.1 Request intake (`api.py`)

1. FastAPI validates the request body with a Pydantic `AskRequest`
   (`question` up to `max_question_chars`, `k` bounded 1–20, `remember` flag,
   `session_id` pattern-validated).
2. Middleware assigns an **8-character request ID**, applies a **sliding-window
   rate limit** (`rate_limit_per_minute`, default 20/min) to `/ask`,
   `/ask_stream`, and `/followups`, and records per-stage timing.
3. Errors are returned in a consistent shape with codes such as
   `payload_too_large` (413), `rate_limited` (429), `unavailable` (503).

### 4.2 Query preparation (`core.py`)

- **Follow-up enrichment.** A short question ("How is it treated?") is combined
  with the previous student turn (via `_enrich_query`) so retrieval keeps the
  topic. This is why the chat can carry context across short follow-ups.
- The enriched query is what is sent to retrieval; history stores the original
  turns.

### 4.3 Hybrid retrieval

Retrieval is **two-stage**:

1. **Vector search** over Chroma (semantic similarity), plus **BM25 keyword
   search** over the same corpus (catches exact terms, drug names, pathogen
   names, abbreviations that embeddings blur).
2. **Reciprocal Rank Fusion (RRF)** merges the ranked lists:
   `score = Σ 1 / (rrf_k + rank)` with `rrf_k = 60` by default.
3. The top `retriever_k` passages (default **5**) are selected from
   `retrieval_candidates` (default **20**).
4. An **optional cross-encoder reranker** (`use_reranker`, **off by default**) can
   reorder the fused list. It is off to keep laptop memory use low.

### 4.4 Prompt construction

- Each retrieved passage is labelled `[S1]`, `[S2]`, … in `_build_context`.
- The RAG system prompt (`_SYSTEM_PROMPT_RAG`) instructs the model to:
  answer only from the passages, cite with `[S#]`, stay under ~150 words, and
  say when the answer is not in the knowledge base.
- There is a separate chat system prompt (`_SYSTEM_PROMPT_CHAT`) for
  non-retrieval conversational replies.
- The canonical not-found line is `"Not found in my knowledge base."` —
  deterministic checks key off the phrase `not found in my knowledge base`.

### 4.5 Generation, streaming, memory

- `llm_adapter.py` calls Ollama (`qwen3:1.7b`) with `llm_num_ctx=2048`,
  `llm_num_predict=256`, `llm_temperature=0.3`, `llm_timeout=300`, and
  **thinking/reasoning disabled** (`llm_reasoning=False`) to keep answers fast on
  CPU-only hardware.
- `/ask_stream` returns **Server-Sent Events**; source metadata is emitted with
  the stream so the browser can render citations as the answer arrives.
- **Session store** keeps per-session history (`max_history=10` turns,
  `max_sessions=200`, `session_ttl=7200 s`).
- **Answer cache** is time-limited (`cache_max=128`, `cache_ttl=3600 s`) to make
  repeated questions cheap.

---

## 5. Configuration reference (`config.py`)

Settings are a single `pydantic-settings` `BaseSettings` with `env_prefix="VET_"`,
so every field can be overridden by environment variable or `.env`. Module-level
constants mirror the defaults for importers.

| Group | Setting | Default |
|-------|---------|---------|
| Vector store | `vector_backend` / `vector_path` | `chroma` / `data/chroma_db` |
| Embeddings | `embedding_backend` / `embedding_model` | `ollama` / `nomic-embed-text` |
| | `embedding_prefixes` | `auto` (`search_query:` / `search_document:`) |
| LLM | `llm_model` | `qwen3:1.7b` |
| | `llm_num_ctx` / `llm_num_predict` / `llm_temperature` | `2048` / `256` / `0.3` |
| | `llm_timeout` / `llm_reasoning` | `300` / `False` |
| Retrieval | `retriever_k` / `retrieval_candidates` | `5` / `20` |
| | `rrf_k` / `use_reranker` | `60` / `False` |
| Cache | `cache_max` / `cache_ttl` | `128` / `3600` |
| Chunking | `chunk_size` / `chunk_overlap` | `600` / `100` |
| Content | `raw_dir` / `staging_dir` / `source_catalog_path` | `data/raw_notes` / `data/staging` / `data/source_metadata.json` |
| | `ingest_cache_dir` / `ocr_min_confidence` | `data/cache` / `70.0` |
| Releases | `offline_only` / `patches_dir` / `backups_dir` | `True` / `data/patches` / `data/backups` |
| | `patch_public_key_path` | `data/patch_signing_public.pem` |
| | private key | `~/.config/vet-ai-tutor/patch_signing_key.pem` |
| | `allow_unsigned_patches` | `False` |
| | `max_patch_bytes` / `max_patch_upload_bytes` | `20 GiB` / `8 GiB` |
| Sessions | `max_history` / `max_sessions` / `session_ttl` | `10` / `200` / `7200` |
| API | `api_host` / `api_port` | `127.0.0.1` / `8000` |
| | `rate_limit_per_minute` / `max_question_chars` | `20` / `1000` |
| | `admin_token` (empty = admin routes disabled) | `""` |
| Logging | `log_level` / `log_format` | `INFO` / `text` |

**Validators enforce invariants:** `retrieval_candidates >= retriever_k`,
`chunk_overlap < chunk_size`, and CORS defaults restricted to localhost unless
explicitly configured. Optional dependency injection points (embedding/LLM
factories) let tests substitute fakes.

---

## 6. Component reference

### 6.1 `core.py` — the tutor

The heart of the runtime. Owns the `Tutor` object that holds the vector store,
BM25 retriever, LLM client, session store, and query cache.

Key responsibilities:
- `retrieve()` → hybrid search + RRF + optional rerank.
- `_build_context()` / `_build_prompt()` → citation-labelled prompt assembly.
- `ask()` / `ask_stream()` → synchronous and streaming response paths.
- `suggest_followups()` → follow-up question suggestions.
- `reset_history()` / `get_history()` / `clear_cache()` → session and cache control.
- `_enrich_query()` → short follow-up expansion using prior turns.
- `_bm25_search()`, `_hybrid_retrieve()`, `_rrf_merge()`, `_rerank()` → retrieval internals.

If the vector store cannot be loaded, the service still starts and reports the
condition through `/health`, but `Tutor.ask()` raises a clear `RuntimeError`
instructing an index rebuild rather than answering from memory.

### 6.2 `embeddings.py`

Wraps Ollama embeddings (`nomic-embed-text`) and applies the correct
`search_query:` / `search_document:` prefixes so that query and document vectors
are produced in the same space. Includes fallbacks and exposes an injectable
factory used by tests.

### 6.3 `llm_adapter.py`

Thin Ollama chat adapter: model name, context/output limits, temperature,
timeouts, and streaming callbacks. Disables thinking mode for speed. Exposes a
factory seam for fake LLMs in tests.

### 6.4 `api.py`

FastAPI application wiring the tutor, sessions, quiz, staging review, and
knowledge updates behind typed endpoints and middleware.

Endpoints:

| Endpoint | Purpose |
|----------|---------|
| `/health` | Model, index, cache, and service status |
| `/ask` | One-shot sourced answer |
| `/ask_stream` | Streaming (SSE) sourced answer |
| `/history`, `/reset` | Read/clear a session's history |
| `/followups` | Suggested follow-up questions |
| `/quiz`, `/quiz/topics` | Serve published quiz questions |
| `/quiz/check` | Server-side grading of a quiz answer |
| `/dev/staging`, `/dev/health`, `/dev/metrics`, `/dev/cache/clear` | Developer/diagnostic routes (token-guarded where appropriate) |
| `/knowledge/update` | Upload a signed knowledge patch and apply it |

Admin routes use `X-Admin-Token` compared with `secrets.compare_digest`; if
`admin_token` is empty the admin capability is disabled. `/knowledge/update`
enforces the upload size cap, verifies the patch, applies it, reloads the tutor,
and restores a backup if application fails.

### 6.5 `observability.py`

Structured logging (text or JSON), request-ID propagation, per-stage timings, and
rolling performance summaries surfaced through `/dev/metrics`. Log level and
format come from settings.

### 6.6 `quiz.py`

Generates, validates, and serves multiple-choice questions:

- 4 options (`OPTION_COUNT=4`).
- Grounding guards: correct answer must be supported
  (`MIN_ANSWER_GROUNDING=0.5`); distractors must not be too well supported
  (`MAX_DISTRACTOR_GROUNDING=0.8`).
- Generated drafts start as `pending_review` with a stable `sha256[:12]` id.
- The published bank lives at `quiz_bank.json` inside the index directory and is
  preserved across rebuilds.
- Grading is server-side via `/quiz/check` (the correct option is not shipped to
  the client before answering).

### 6.7 `answer_checks.py`

Deterministic, model-free answer-quality checks used by evaluation and tests:

- not-found detection,
- citation presence and validity (`cited_passages`, `invalid_citations`),
- key-term recall (content words from the reference answer),
- grounding / unsupported-term detection against retrieved passages.

`summarize_checks()` aggregates these into rates such as citation rate, not-found
rate, mean key-term recall, and mean grounding.

### 6.8 `signing.py`

Ed25519 signing for knowledge patches. `generate_keypair()` writes the private
key with mode `0600`; the public key ships with installs. `sign()` produces a
base64 signature, `verify()` checks it. Patch manifests carry `manifest.sig`.

---

## 7. Knowledge lifecycle

There are two intake paths plus release packaging.

### 7.1 Course files → full rebuild (primary path)

1. Place documents in `data/raw_notes/`.
2. Draft bibliographic metadata from file properties and names
   (`scripts/draft_source_metadata.py`).
3. Review title, author, publisher/course, year, URL, and tier; approve the source
   in the catalog (`vet_ai_tutor/devtools/catalog.py`).
4. Dry-run report: unsupported, unreadable, unapproved, and scanned files are
   listed without indexing (`scripts/rebuild_vectorstore.py --dry-run`).
5. Full rebuild (`vet_ai_tutor/ingestion/rebuild.py`):
   - walk raw notes, validate provenance, load text, tag metadata;
   - split into 600-char chunks with 100-char overlap;
   - embed through the **content-hash embedding cache**
     (`ingestion/embedding_cache.py`) so unchanged text is not re-embedded;
   - build the index **atomically**.

### 7.2 Web / staged records → incremental ingest

1. Harvest only HTTPS pages on whitelisted tier-1/tier-2 domains
   (`scripts/harvester.py`).
2. Strip hidden content and flag possible prompt-injection / AI-directed
   instructions.
3. Structure content by veterinary topic (`ingestion/staging.py`, `TOPICS`).
4. Review provenance and warnings in the staging dashboard.
5. Approve and incrementally ingest; **duplicate content hashes are rejected**.

### 7.3 Atomic index build (`ingestion/indexer.py`)

- Builds into a temporary directory beside the target, then swaps atomically.
- Backs up the existing index to
  `data/backups/backup_<backend>_rebuild_<stamp>` before swapping.
- Writes `index_info.json` recording embedding profile, prefixes, chunk size and
  overlap, so mismatches can be detected and warned about.
- **Preserves `quiz_bank.json`** across rebuilds.
- Refuses to publish an empty index; restores the previous one on failure.

### 7.4 Readers (`ingestion/loaders.py`)

PDF (`pypdfium2`), DOCX (`python-docx`), PPTX/PPTM (`python-pptx`, including
tables, grouped shapes, and speaker notes), legacy DOC/PPT via LibreOffice, CSV
and text. OCR results are cached separately and originals are left intact. No
PyTorch dependency — the loaders are deliberately lightweight.

### 7.5 Release (`scripts/create_data_patch.py`, `scripts/apply_data_patch.py`, `scripts/build_offline_bundle.py`)

- A knowledge patch packages the active index (and quiz bank) with checksums and
  an Ed25519 signature.
- An offline install verifies signature, format, embedding profile, archive
  paths, and source provenance before applying, with backup and rollback.
- Offline bundles are **Linux/Python-version specific** and built on a machine
  with the same OS/Python as the target.

---

## 8. Data model & on-disk artifacts

| Path | Contents | Tracked? |
|------|----------|----------|
| `data/chroma_db/` | Active Chroma index (collection `langchain`) + `index_info.json` | gitignored |
| `data/vectorstore/` | Legacy FAISS index (fallback backend) | gitignored |
| `data/raw_notes/` | Source documents | gitignored |
| `data/source_metadata.json` | Reviewed source catalog | tracked |
| `data/source_metadata.draft.json` | Auto-drafted metadata | gitignored |
| `data/staging/` | Harvested/staged records awaiting review | gitignored |
| `data/cache/` | Embedding cache | gitignored |
| `data/backups/` | Pre-rebuild index backups | gitignored |
| `data/patches/` | Signed knowledge patches | gitignored |
| `data/jobs/` | Background job status/log files | gitignored |
| `data/eval/` | QA set, benchmark and retrieval results | partially gitignored |
| `archive/` | Generated reports (rebuild summary, raw-note inspection) | gitignored |

Current workspace facts (2026-11-24):
- Active index: **Chroma**, collection `langchain`, **30,734 chunks**.
- Embedding profile: `nomic-embed-text`, `search_query:` / `search_document:`,
  chunk 600 / overlap 100.
- Source catalog: **461** entries.
- Raw notes: **465** files (not all necessarily supported/indexed).
- Published quiz bank: **none present**.
- Signing keys / patches: **absent** (`data/patch_signing_public.pem` and the
  private key are missing; `data/patches/` does not exist).
- A legacy **FAISS** index still exists at `data/vectorstore/` but is not active.

---

## 9. Security & safety controls

| Control | Implementation |
|---------|----------------|
| Provenance fail-closed | `provenance.validate_provenance` rejects missing required fields, bad years, non-tier-1/2, non-HTTPS/file schemes, non-whitelisted domains, and `_needs_review` records |
| Source whitelist | HTTPS-only, parent-domain match against the whitelist |
| Ingestion prompt-injection defence | Hidden-content stripping + injection-warning flags that must be reviewed |
| Duplicate-content guard | Content hashes; staged duplicates rejected |
| Admin auth | `X-Admin-Token` compared with `secrets.compare_digest`; disabled when token empty |
| Rate limiting | Sliding 60-second window on answer/follow-up endpoints |
| Request validation | Pydantic bounds on question length, `k`, session IDs, upload size |
| Patch trust | Ed25519 signatures; private key `0600`; `allow_unsigned_patches=False` by default |
| Patch application safety | Size caps, path/checksum verification, backup + rollback |
| Network posture | `offline_only=True`, API bound to `127.0.0.1`, localhost CORS defaults |
| Index safety | Atomic swap, empty-index refusal, backup retention |

---

## 10. Evaluation & current evidence

### 10.1 Tooling

- `scripts/evaluate_retrieval.py` — label-only retrieval scoring against
  `data/eval/golden_v2.json`: Recall@5, Recall@20, MRR overall and per category,
  `--split tune|heldout`, `--mode hybrid|vector`, `--repeat` variance comparison,
  and a `--min-recall` CI gate. A retrieved chunk counts as relevant only when
  its source file (and page, when labelled) matches a reviewed `sources` entry;
  items without labels are skipped, so unlabelled data cannot produce a
  misleading score. Results are written to
  `data/eval/baselines/<date>/retrieval_<mode>_<split>_<timestamp>.json`.
- `data/eval/golden_v2.json` — Phase 0 golden set (schema v2). Each item carries
  `id`, `category`, `question`, `answer`, `answerable`, `species`, `drug`,
  `required_facts`, `forbidden`, `sources: [{file, page}]`, `reviewed_by`,
  `split` and `review_status`. 50 items were migrated from `qa_pairs.json`,
  q1 and q33 were corrected, and the tune/held-out split is deterministic
  (sha256 of the id, 30 % held out). **All items are
  `review_status: pending_vet_review` with empty `sources`, so the Phase 0
  baseline is blocked until a named veterinarian reviews them.**
- `scripts/review_qa_sources.py` — human labelling tool. It defaults to
  `golden_v2.json`, writes the golden `sources: [{file, page}]` shape (legacy
  question lists keep `source`/`page`), records `reviewed_by` from `--reviewer`,
  and saves after every answer. `n` records a retrieval miss; `m` accepts
  `file.pdf#page`.
- `scripts/benchmark.py` — end-to-end answer benchmark (semantic similarity,
  keyword F1, combined score, timing) with optionally answer-checks. It accepts
  both the legacy question list and the `golden_v2.json` wrapper.
- `answer_checks.py` — deterministic citation/grounding metrics.
- Optional local RAGAS evaluation (the `eval` dependency group).
- Maintainer dashboard (`app_pages/evaluation.py`) runs the evaluator with
  `--top`, `--mode` and `--split`, and reads history from both
  `data/eval/results_*.json` (legacy) and `data/eval/baselines/*/retrieval_*.json`
  (label-only runs). Its question metrics use `golden_v2.json` when present.

### 10.2 Latest benchmark (Chroma, k=5, 10 questions)

Historical end-to-end run against the older, unlabelled QA set (predates
`golden_v2.json`; not a retrieval baseline). Run
`data/eval/benchmark_chroma_1795519179.json` on
Intel i7-7600U / 4 cores / 15.5 GB / no GPU / Python 3.13.14:

| Metric | Value |
|--------|-------|
| Correct / partial / incorrect | 1 / 2 / 7 |
| Accuracy | **10.0 %** |
| Avg combined score | 0.4899 |
| Avg semantic similarity | 0.7248 |
| Avg keyword F1 | 0.1373 |
| Total time / avg per question | 489.1 s / 48.91 s |
| Init time | 6.2 s |
| Citation rate | 1.0 |
| Answers with invalid citations | 0 |
| Mean key-term recall | 0.4647 |
| Mean grounding | 0.832 |
| Not-found rate | 0.0 |

### 10.3 Honest interpretation

- **Do not present 10 % as an accuracy figure for the product.** The QA set has
  **50 questions and 0 reviewed source labels**. Without ground-truth
  source/page labels, a "wrong" answer may simply be matching the reference text
  loosely; retrieval cannot be scored properly.
- The gaps are informative: **keyword F1 is very low (0.137)** while semantic
  similarity is high — the model writes plausibly but omits expected key terms.
  **Key-term recall 0.465** points at answer coverage, not retrieval collapse.
- Citation discipline is currently strong (citation rate 1.0, zero invalid
  citations), which is the property the checks are designed to protect.
- CPU-only latency (~49 s/question) is a hardware property, not a defect; the
  default model and thinking-off setting exist for this reason.

### 10.4 Phase 0 status (2026-11-25)

- Starting point frozen outside version control at
  `/home/nyuki/dev/vet-ai-tutor-baselines/2026-11-25/`: `chroma_db` copy (229 MB),
  `index_info.json`, config snapshot, `.env`, Python version, `uv.lock` hash,
  HEAD SHA, git status, and the dirty working-tree patch. `README.md` there
  records what the patch does and does not capture (it is a mid-Phase-0
  snapshot; untracked files and later edits are listed explicitly).
- `golden_v2.json` exists with 50 migrated items, q1/q33 corrected, and a
  36 tune / 14 held-out split. All items are **pending vet review** and have no
  source/page labels.
- `scripts/evaluate_retrieval.py` now refuses to score unlabelled data and
  reports: `Loaded 50 items ... 0 labelled, 50 unlabelled` then
  `No source-labelled items to score.` Therefore **no retrieval baseline exists
  yet**; this is blocked, not skipped.
- Six known RAG safety gaps are pinned as strict-xfail tests in
  `tests/test_rag_safety.py` (greeting+question, repeated table cells, context
  breakout/fake citations, cross-topic follow-up enrichment, invented drug
  grounding, unsupported dose numbers). `strict=True` forces the marker to be
  removed when each bug is fixed.

**Next evaluation steps (human-gated):** a named veterinarian runs
`python scripts/review_qa_sources.py --reviewer "<name>"`, which adds
`sources: [{file, page}]` and `reviewed_by`; then run
`python scripts/evaluate_retrieval.py --split tune` and `--split heldout` to
record the retrieval baseline, and measure answers with
`python scripts/benchmark.py --qa data/eval/golden_v2.json --ragas` plus vet
grading.

---

## 11. Testing & tooling

- **Test suite:** 179 pytest tests (`tests/`): 173 passing plus 6 strict-xfail
  regression tests for known RAG safety gaps (`tests/test_rag_safety.py`).
  They are fake-backed (fake embeddings, fake LLM) so they need no Ollama or
  model downloads. Coverage spans core, API, config, ingestion, safety, quiz,
  dashboard, and metrics.
- **Lint/type:** `ruff` (E/F/W/B/UP, line length 120) and `mypy`
  (`vet_ai_tutor`, Python 3.10 target).
- **Packaging:** `uv` with `uv.lock`; `requirements.txt` is exported from the lock.
- **CI:** `.github/workflows/ci.yml` lives at the **parent** repository root
  (`/home/nyuki/dev/Vet.AI.tutor/.github/`), not inside `vet-ai-tutor/`. It runs
  from `working-directory: vet-ai-tutor` on Python 3.10, 3.12 and 3.13, checks
  that `requirements.txt` matches `uv.lock`, then runs ruff, mypy and pytest.
  The app directory is a nested git repository, so check CI in the parent repo,
  not here.
- Pre-commit is configured as a dev dependency.

Run locally:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy
```

---

## 12. Current gaps & risks

| Risk | Detail | Suggested action |
|------|--------|------------------|
| **RAG safety gaps (pinned)** | Greeting+question short-circuits retrieval; repeated table cells shift columns; `</context >` and `[S9]` pass through retrieved text; short unrelated questions get the previous topic prepended; question words count as grounding support; dose numbers are never checked | Fixed one at a time; delete the matching strict-xfail test in `tests/test_rag_safety.py` with each fix |
| **No published quiz bank** | Code can generate/review/publish, but `quiz_bank.json` is absent, so quiz mode serves nothing | Generate drafts, review, publish |
| **No signing keys / patches** | Offline-update path cannot be demonstrated end to end | Generate keypair, back up private key, rehearse create→apply→rollback |
| **Unlabeled QA set (Phase 0 blocked)** | `golden_v2.json` has 50 items, all `pending_vet_review` with 0 source/page labels; the harness refuses to score them | Named veterinarian must review and label items before a baseline exists |
| **Legacy FAISS index** | `data/vectorstore/` still present but inactive | Document or remove to avoid confusion |
| **Low keyword F1 / key-term recall** | Answers omit expected terms | Tune prompt/retrieval, consider larger model for evaluation |
| **CPU latency** | ~49 s/question | Expected on this hardware; note in demos |

---

## 13. Operational runbook

### First-time setup
```bash
bash scripts/setup_env.sh            # create .venv, install deps
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
python scripts/draft_source_metadata.py   # draft catalog from raw notes
# review/approve in dashboard → Sources
python scripts/rebuild_vectorstore.py     # build the index
```

### Run the app
```bash
bash scripts/start.sh
# → checks venv, starts Ollama if needed, checks index, opens browser
# → override port: VET_API_PORT=8001 bash scripts/start.sh
```

### Developer dashboard
```bash
streamlit run dev_dashboard.py    # http://localhost:8502
```

### Rebuild / evaluate / release
```bash
python scripts/rebuild_vectorstore.py --dry-run   # see what would change
python scripts/rebuild_vectorstore.py             # atomic rebuild + backup
python scripts/evaluate_retrieval.py              # Recall@k / MRR
python scripts/benchmark.py --limit 10            # answer benchmark
python scripts/create_data_patch.py --version v2.2
python scripts/apply_data_patch.py <patch>
python scripts/build_offline_bundle.py ...
```

### Health & diagnostics
- `GET /health` — model/index/cache status.
- `GET /dev/metrics` — rolling timings and rates.
- Dashboard → Release shows signing-key and job status.

---

## 14. Glossary

- **RAG** — Retrieval-Augmented Generation: retrieve passages, then let an LLM
  answer from them.
- **Chunk** — a fixed-size slice of a document (600 chars / 100 overlap) stored as
  a retrievable unit.
- **BM25** — classic keyword ranking function; complements vector search.
- **RRF** — Reciprocal Rank Fusion; rank-based merge of multiple result lists.
- **Provenance** — bibliographic + trust metadata required before a source may be
  indexed.
- **Tier 1 / Tier 2** — approved trust levels for sources; only these are
  eligible.
- **Embedding profile** — the model + prefixes + chunk settings an index was
  built with; mismatches require a rebuild.
- **Knowledge patch** — a signed package that updates an offline install's index.
- **Ed25519** — elliptic-curve signature scheme used for patch trust.
