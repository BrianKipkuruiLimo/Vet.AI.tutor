"""Central configuration for Vet AI Tutor.

All settings can be overridden via environment variables.
Values are validated at import time to catch misconfiguration early.
"""
import os
import logging

# Prevent Chroma's optional anonymous usage telemetry in offline deployments.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Vector database
# ---------------------------------------------------------------------------
# Backend: "chroma" (recommended) or "faiss" (legacy fallback)
VECTOR_BACKEND = os.environ.get("VET_VECTOR_BACKEND", "chroma")
VECTOR_PATH = os.environ.get("VET_VECTOR_PATH", "data/chroma_db")

# ---------------------------------------------------------------------------
# Embedding settings
# ---------------------------------------------------------------------------
# EMBEDDING_BACKEND: "ollama" (recommended, zero extra deps) or "huggingface"
EMBEDDING_BACKEND = os.environ.get("VET_EMBEDDING_BACKEND", "ollama")
# Ollama: nomic-embed-text (fast, small). HuggingFace: all-MiniLM-L6-v2
EMBEDDING_MODEL = os.environ.get("VET_EMBEDDING_MODEL", "nomic-embed-text")

# Task prefixes some embedding models were trained with (e.g. nomic-embed-text
# expects "search_query: " / "search_document: "). "auto" applies the known
# prefixes for the configured model; "off" disables them. Changing this
# requires rebuilding the index, because stored vectors must match queries.
EMBEDDING_PREFIXES = os.environ.get("VET_EMBEDDING_PREFIXES", "auto").lower()

# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------
# Defaults are sized for a 2-core/4-thread laptop CPU with ~8 GB free RAM and
# no GPU. qwen3:1.7b answers in roughly 20-40 s there; qwen3:4b gives better
# answers at about half the speed.
LLM_MODEL = os.environ.get("VET_LLM_MODEL", "qwen3:1.7b")
OLLAMA_KEEP_ALIVE = os.environ.get("VET_OLLAMA_KEEP_ALIVE", "30m")
# Context must fit the system prompt + RETRIEVER_K chunks + the answer.
LLM_NUM_CTX = int(os.environ.get("VET_LLM_NUM_CTX", "2048"))
LLM_NUM_PREDICT = int(os.environ.get("VET_LLM_NUM_PREDICT", "256"))
LLM_TEMPERATURE = float(os.environ.get("VET_LLM_TEMPERATURE", "0.3"))
LLM_TIMEOUT = int(os.environ.get("VET_LLM_TIMEOUT", "300"))
# Qwen3 "thinking" adds hundreds of hidden tokens per answer — far too slow on
# a CPU. Off by default; set VET_LLM_REASONING=1 to enable it.
LLM_REASONING = os.environ.get("VET_LLM_REASONING", "0").lower() in {"1", "true", "yes"}

# ---------------------------------------------------------------------------
# Retrieval settings
# ---------------------------------------------------------------------------
RETRIEVER_K = int(os.environ.get("VET_RETRIEVER_K", "5"))
# Candidates fetched from each retriever (vector, BM25) before fusion/reranking.
RETRIEVAL_CANDIDATES = int(os.environ.get("VET_RETRIEVAL_CANDIDATES", "20"))
# Reciprocal Rank Fusion constant (60 is the value from the original RRF paper).
RRF_K = int(os.environ.get("VET_RRF_K", "60"))

# ---------------------------------------------------------------------------
# Input data
# ---------------------------------------------------------------------------
RAW_DIR = os.environ.get("VET_RAW_DIR", "data/raw_notes")

# Chunking defaults
CHUNK_SIZE = int(os.environ.get("VET_CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.environ.get("VET_CHUNK_OVERLAP", "100"))

# File extensions to skip during ingestion
SKIP_EXTENSIONS = {
    ".bak", ".jpg", ".jpeg", ".png", ".gif", ".bmp",
    ".zip", ".rar", ".mp4", ".mp3", ".wav",
}

# ---------------------------------------------------------------------------
# Ingestion pipeline (developer-only)
# ---------------------------------------------------------------------------
STAGING_DIR = os.environ.get("VET_STAGING_DIR", "data/staging")
WHITELIST_PATH = os.environ.get("VET_WHITELIST_PATH", "data/whitelist.json")
SOURCE_CATALOG_PATH = os.environ.get("VET_SOURCE_CATALOG_PATH", "data/source_metadata.json")
PATCHES_DIR = os.environ.get("VET_PATCHES_DIR", "data/patches")
BACKUPS_DIR = os.environ.get("VET_BACKUPS_DIR", "data/backups")
ADMIN_TOKEN = os.environ.get("VET_ADMIN_TOKEN", "")
# Knowledge patches must carry an Ed25519 signature that verifies against this
# public key. Without the key file, patches are refused unless
# VET_ALLOW_UNSIGNED_PATCHES=1 (development only).
PATCH_PUBLIC_KEY_PATH = os.environ.get("VET_PATCH_PUBLIC_KEY_PATH", "data/patch_signing_public.pem")
PATCH_SIGNING_KEY_PATH = os.environ.get(
    "VET_PATCH_SIGNING_KEY",
    os.path.join(os.path.expanduser("~"), ".config", "vet-ai-tutor", "patch_signing_key.pem"),
)
ALLOW_UNSIGNED_PATCHES = os.environ.get("VET_ALLOW_UNSIGNED_PATCHES", "0").lower() in {"1", "true", "yes"}
OFFLINE_ONLY = os.environ.get("VET_OFFLINE_ONLY", "1").lower() not in {"0", "false", "no"}

# Source credibility tiers
SOURCE_TIERS = {"tier_1", "tier_2", "tier_3", "unverified"}

# Supported document extensions and their loader types
SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "doc",
    ".pptx": "pptx",
    ".pptm": "pptx",
    ".ppt": "ppt",
    ".txt": "txt",
    ".json": "json",
    ".csv": "csv",
    ".md": "markdown",

}

# ---------------------------------------------------------------------------
# History & caching
# ---------------------------------------------------------------------------
MAX_HISTORY = int(os.environ.get("VET_MAX_HISTORY", "10"))
# Each browser tab / API client gets its own conversation, keyed by session_id.
MAX_SESSIONS = int(os.environ.get("VET_MAX_SESSIONS", "200"))
SESSION_TTL = int(os.environ.get("VET_SESSION_TTL", "7200"))  # seconds idle

# ---------------------------------------------------------------------------
# Production API settings
# ---------------------------------------------------------------------------
# Localhost only by default. Set VET_API_HOST=0.0.0.0 to serve a classroom LAN.
API_HOST = os.environ.get("VET_API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("VET_API_PORT", "8000"))
# Comma-separated allowed origins (e.g. "http://localhost:3000,https://myapp.com")
API_CORS_ORIGINS = os.environ.get(
    "VET_CORS_ORIGINS", f"http://localhost:{API_PORT},http://127.0.0.1:{API_PORT}"
)
# Per-client limit on question endpoints (0 disables). Protects a CPU-bound host.
RATE_LIMIT_PER_MINUTE = int(os.environ.get("VET_RATE_LIMIT_PER_MINUTE", "20"))
MAX_QUESTION_CHARS = int(os.environ.get("VET_MAX_QUESTION_CHARS", "1000"))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(path: str) -> str:
    """Resolve a configured relative path against the project root."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)

# ---------------------------------------------------------------------------
# Startup validation
# ---------------------------------------------------------------------------
_VALID_BACKENDS = {"chroma", "faiss"}
_VALID_EMBED_BACKENDS = {"ollama", "huggingface"}

if VECTOR_BACKEND not in _VALID_BACKENDS:
    raise ValueError(f"VET_VECTOR_BACKEND must be one of {_VALID_BACKENDS}, got '{VECTOR_BACKEND}'")

if EMBEDDING_BACKEND not in _VALID_EMBED_BACKENDS:
    raise ValueError(f"VET_EMBEDDING_BACKEND must be one of {_VALID_EMBED_BACKENDS}, got '{EMBEDDING_BACKEND}'")

if RETRIEVER_K < 1 or RETRIEVER_K > 50:
    raise ValueError(f"VET_RETRIEVER_K must be 1-50, got {RETRIEVER_K}")

if CHUNK_SIZE < 100:
    raise ValueError(f"VET_CHUNK_SIZE must be >= 100, got {CHUNK_SIZE}")

if EMBEDDING_PREFIXES not in {"auto", "off"}:
    raise ValueError(f"VET_EMBEDDING_PREFIXES must be 'auto' or 'off', got '{EMBEDDING_PREFIXES}'")

if RETRIEVAL_CANDIDATES < RETRIEVER_K:
    raise ValueError(
        f"VET_RETRIEVAL_CANDIDATES ({RETRIEVAL_CANDIDATES}) must be >= VET_RETRIEVER_K ({RETRIEVER_K})"
    )

if LLM_NUM_CTX < 512:
    raise ValueError(f"VET_LLM_NUM_CTX must be >= 512, got {LLM_NUM_CTX}")

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(f"VET_CHUNK_OVERLAP ({CHUNK_OVERLAP}) must be < VET_CHUNK_SIZE ({CHUNK_SIZE})")

logger.debug(
    "Config loaded: backend=%s, embed=%s/%s, llm=%s, k=%d",
    VECTOR_BACKEND, EMBEDDING_BACKEND, EMBEDDING_MODEL, LLM_MODEL, RETRIEVER_K,
)
