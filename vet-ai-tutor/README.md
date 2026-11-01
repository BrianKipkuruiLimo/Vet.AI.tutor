# Vet AI Tutor

Vet AI Tutor is an offline veterinary learning assistant. It uses retrieval-augmented generation (RAG): a local knowledge index supplies reviewed source passages to a local Ollama model, which answers only from those passages and cites them as `[S1]`, `[S2]`. The model is not fine-tuned on the ingested data, and nothing needs the internet at runtime.

## Hardware and model choice

The defaults are tuned for a modest laptop CPU with no GPU. Reference machine:

| Component | Spec |
|---|---|
| CPU | Intel Core i7-7600U (2 cores / 4 threads, 2.8 GHz) |
| RAM | 16 GB (about 7 GB free while running) |
| GPU | Intel HD 620 integrated, not used by Ollama |

On that machine, with the default **`qwen3:1.7b`** model (1.4 GB):

| Measurement | Result |
|---|---|
| Model load | about 3 s |
| First words of an answer | about 9 s |
| Full answer | 15–40 s, depending on how much context is retrieved |
| Repeated question | instant (served from the cache) |

The app turns off Qwen3's "thinking" mode, which would otherwise add hundreds of hidden tokens to every answer and make CPU replies several times slower.

| Model | Size | When to use it |
|---|---|---|
| `qwen3:1.7b` (default) | 1.4 GB | Best balance on a 2-core CPU; follows citation rules well |
| `qwen3:4b` | 2.5 GB | Better answers at about half the speed; needs about 4 GB of free RAM |
| `qwen3:0.6b` | 0.5 GB | Very old or low-RAM machines; weaker at sticking to the sources |

Switch models with `VET_LLM_MODEL`, for example `VET_LLM_MODEL=qwen3:4b python -m vet_ai_tutor.api`. If answers are cut short, raise `VET_LLM_NUM_PREDICT` (default 256 tokens). If retrieved passages don't fit in the context window, raise `VET_LLM_NUM_CTX` (default 2048). Larger values for either use more RAM and make answers slower.

## Quick start

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
python -m vet_ai_tutor.api
```

Open `http://localhost:8000`. The server listens on localhost only. To serve other devices on a classroom LAN, set `VET_API_HOST=0.0.0.0` and add their address to `VET_CORS_ORIGINS`.

The Streamlit app is an alternative interface: `bash scripts/start.sh` (port 8501). Each browser tab keeps its own conversation in both interfaces.

## How a question is answered

1. **Short follow-ups are expanded.** A question like "how is it treated?" has the previous question added in front of it before searching.
2. **Two searches run.** Vector search (`nomic-embed-text`) finds passages with similar meaning. BM25 keyword search finds exact terms such as drug or pathogen names.
3. **The results are fused** with Reciprocal Rank Fusion, so a strong keyword match is not crowded out by vector results.
4. **The top `k` passages (default 5) go to the model**, marked as reference text rather than instructions. The model must cite them, or reply "Not found in my knowledge base."
5. **The answer streams to the browser** as Server-Sent Events. The sources are sent in the same response, so the LLM runs once per question.

## Environments

Knowledge collection, scraping, review, and index creation are developer tasks. Offline users receive a built application, the Ollama runtime and models, and a vetted knowledge index. They ask questions and may install a **signed** knowledge patch. They never ingest source documents.

## Developer ingestion workflow

### Local documents (lecture notes, PDFs, slides)

1. Put the files in `data/raw_notes/`.
2. Draft metadata entries automatically:

   ```bash
   python scripts/draft_source_metadata.py --course "BVM" --default-author "Your institution"
   ```

   This reads titles, authors and years from each file's properties and its filename, and writes them to `data/source_metadata.draft.json`. Every draft is marked `"_needs_review": true` and has an empty `source_tier`, so it can't be indexed by accident.
3. Review each draft:
   - check `source_title`, `author`, `journal` (the course or publisher) and `publication_year`;
   - set `source_tier` to `tier_1` or `tier_2`;
   - delete `_needs_review` and `_detected`;
   - move the entry into `data/source_metadata.json`.

   You can approve files in batches. Files without a reviewed entry are skipped and listed in the rebuild output.
4. Rebuild the index:

   ```bash
   python scripts/rebuild_vectorstore.py
   ```

   The script builds the new index beside the current one, keeps a backup, and swaps it in only when at least one reviewed chunk exists. It also writes `index_info.json`, which records the embedding model and the prefixes the index was built with.

> **Rebuild required after this upgrade.** `nomic-embed-text` expects the prefixes `search_query:` / `search_document:`, which the app now applies. An index built before this change has no `index_info.json`; the app still works with it, but shows a warning and retrieves less accurately until you rebuild.

A full rebuild replaces the whole index, including records added through staged ingestion. Re-run `ingest_staged.py` for those records after a rebuild.

### Web sources

`data/whitelist.json` fails closed: only HTTPS URLs on listed tier 1 or tier 2 domains are allowed, including after redirects. The harvester removes hidden HTML (a common way to plant instructions for an AI) and flags any text that looks like a command to a model:

```bash
python scripts/harvester.py --url https://approved.example/vet-topic \
  --species cattle --category domestic \
  --source-title "Source title" --author "Verified author" \
  --journal "Journal or publisher" --year 2025
python scripts/ingest_staged.py --review
python scripts/ingest_staged.py --show staged_record.json
python scripts/ingest_staged.py --approve staged_record.json
python scripts/ingest_staged.py
```

Only approved records with complete provenance and an approved tier are ingested. Records with `injection_warnings` are refused until you remove the flagged text, or confirm it is harmless by setting `"injection_warnings_reviewed": true`. Exact duplicate content is rejected.

The developer dashboard (uploads, scraping, review, ingestion, patches) must stay bound to localhost:

```bash
streamlit run dev_dashboard.py --server.address 127.0.0.1 --server.port 8502
```

## Knowledge patches (signed)

Patches are signed with Ed25519, so an offline machine only accepts updates made by the holder of your private key. Checksums alone would not be enough: anyone who can build a ZIP can also compute matching checksums.

Do this once, on the developer machine:

```bash
python scripts/generate_signing_key.py
```

- The private key is written to `~/.config/vet-ai-tutor/patch_signing_key.pem`. Keep it secret and back it up; if it is lost, new patches can't be signed for existing installs.
- The public key is written to `data/patch_signing_public.pem`. Commit it; it ships with the app.

For each release, stop the app and run:

```bash
python scripts/create_data_patch.py --version v2.1
```

Transfer the ZIP from `data/patches/` by USB. On the offline machine, choose **Update Knowledge Base** in the web UI and enter the developer token, or run:

```bash
python scripts/apply_data_patch.py --patch data/patches/vet_ai_data_patch_v2.1.zip
```

The apply step checks, in order:
- the signature;
- that the patch format, vector backend, embedding model and prefixes match this install;
- that every archive path is safe;
- the checksums;
- that every vector carries provenance.

It then stages the new index beside the active one, keeps a backup, and swaps them atomically. Roll back with `python scripts/apply_data_patch.py --rollback`.

If no public key is installed, patches are refused. For local development only, `VET_ALLOW_UNSIGNED_PATCHES=1` together with `create_data_patch.py --unsigned` skips signing. The API update route also requires `VET_ADMIN_TOKEN`.

## Offline deployment bundle (Linux)

Build on an internet-connected machine with the same Linux architecture and Python version as the target. Install the approved Ollama models, generate the signing key, and download Ollama's offline `.deb` installer first:

```bash
python scripts/build_offline_bundle.py \
  --model-store "$HOME/.ollama/models" \
  --ollama-installer ./ollama-linux-amd64.deb \
  --output ./dist/vet-ai-tutor-offline.zip
```

On the offline machine, extract the archive, run `./install_offline.sh`, and start the app with `./run_offline.sh`. The bundle includes the patch public key and creates a private developer token in `.admin_token`; keep that file private. `VET_OFFLINE_ONLY=1` (the default) stops the embedding fallback from reaching the network.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, model, chunk count, cache stats, active sessions, index warnings |
| POST | `/ask` | `{question, k?, remember?, session_id?}` → answer, sources, citations |
| POST | `/ask_stream` | Same input; Server-Sent Events `sources`, `token`…, `done` (or `error`) |
| GET | `/history?session_id=` | One session's conversation |
| POST | `/reset` | `{session_id}`: clear one session's conversation |
| POST | `/followups` | Suggested follow-up questions |
| GET | `/dev/staging`, `/dev/health` | Developer status (`X-Admin-Token` required) |
| POST | `/dev/cache/clear` | Clear cached answers (`X-Admin-Token` required) |
| POST | `/knowledge/update` | Apply a signed patch (`X-Admin-Token` required) |

Every error response has the same shape: `{"error", "detail", "request_id"}`. Question endpoints are rate-limited per client (`VET_RATE_LIMIT_PER_MINUTE`, default 20) to protect a CPU-bound host. Interactive docs are at `/docs`.

## Tests, linting and evaluation

```bash
pip install -r requirements-dev.txt
ruff check .
mypy
pytest -q
```

The tests use fakes, so they need neither Ollama nor an index. CI (`.github/workflows/ci.yml` at the repository root) runs all three on Python 3.10 and 3.12. To lint on every commit, run `pre-commit install` from the repository root.

Measure retrieval quality after every change to chunking, the embedding model or retrieval settings:

```bash
python scripts/evaluate_retrieval.py                  # hybrid recall@k and MRR
python scripts/evaluate_retrieval.py --mode vector    # compare with vector-only
python scripts/evaluate_retrieval.py --limit 20 --min-recall 0.5   # fails below 50%
python scripts/benchmark.py                           # answer quality and speed
```

A QA item in `data/eval/qa_pairs.json` counts as found when a retrieved chunk comes from its `source` file (and `page`, if given). Items without `source` fall back to matching words from the answer, which is less reliable, so adding `source` to each item is the most useful way to improve the evaluation set.

## Configuration

All settings are in `vet_ai_tutor/config.py` and can be overridden with `VET_`-prefixed environment variables. The ones you're most likely to change:

| Variable | Default | Meaning |
|---|---|---|
| `VET_LLM_MODEL` | `qwen3:1.7b` | Ollama model for answers |
| `VET_LLM_NUM_CTX` / `VET_LLM_NUM_PREDICT` | `2048` / `256` | Context window and answer length (tokens) |
| `VET_LLM_REASONING` | `0` | Qwen3 thinking mode; very slow on CPU |
| `VET_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model; changing it requires a rebuild |
| `VET_RETRIEVER_K` / `VET_RETRIEVAL_CANDIDATES` | `5` / `20` | Passages sent to the model / candidates per search |
| `VET_CHUNK_SIZE` / `VET_CHUNK_OVERLAP` | `600` / `100` | Characters per chunk; changing them requires a rebuild |
| `VET_API_HOST` / `VET_API_PORT` | `127.0.0.1` / `8000` | Server bind address |
| `VET_ADMIN_TOKEN` | unset | Enables the developer routes |
| `VET_USE_RERANKER` | `0` | Cross-encoder re-ranking (needs `sentence-transformers` and a cached model) |

The vector backend is Chroma; FAISS remains available as a legacy fallback.
