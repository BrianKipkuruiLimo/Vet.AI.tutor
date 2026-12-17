"""Central configuration for Vet AI Tutor.

Every setting is a typed field on `Settings`, read from `VET_*` environment
variables or a `.env` file in the project root (environment wins). Values are
validated at import, so a bad value fails fast with the variable's name.

The module-level constants below (LLM_MODEL, VECTOR_PATH, ...) are kept for
existing imports; new code can use `get_settings()`.

    python -m vet_ai_tutor.config                 # show settings and their source
    python -m vet_ai_tutor.config --env-example   # print a documented .env template
"""
import difflib
import logging
import os
import sys
from functools import lru_cache
from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Prevent Chroma's optional anonymous usage telemetry in offline deployments.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_FILE = os.path.join(PROJECT_ROOT, ".env")
ENV_PREFIX = "VET_"

# Session id used when a client does not send one.
DEFAULT_SESSION = "default"

# Staging-area bookkeeping files, excluded from the reviewable record list.
HARVEST_LOG_FILE = "harvest_log.json"
INGEST_LOG_FILE = "ingest_log.json"
INGESTED_HASHES_FILE = "ingested_hashes.json"
STAGING_LOG_FILES = (HARVEST_LOG_FILE, INGEST_LOG_FILE, INGESTED_HASHES_FILE)


def project_path(path: str) -> str:
    """Resolve a configured relative path against the project root."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _default_signing_key() -> str:
    return os.path.join(os.path.expanduser("~"), ".config", "vet-ai-tutor", "patch_signing_key.pem")


class Settings(BaseSettings):
    """All runtime settings. Field `foo_bar` is read from `VET_FOO_BAR`."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX, env_file=ENV_FILE, env_file_encoding="utf-8",
        extra="ignore",  # unknown VET_* names are reported by warn_unknown_variables()
        validate_default=True,
    )

    # --- Vector database --------------------------------------------------
    vector_backend: Literal["chroma", "faiss"] = Field(
        "chroma", description="Vector store: chroma (recommended) or faiss (legacy fallback)")
    vector_path: str = Field("data/chroma_db", description="Directory of the active knowledge index")
    allow_faiss_deserialization: bool = Field(
        False,
        description="Allow FAISS indexes to be loaded via pickle; enable only for trusted build artifacts")

    # --- Embeddings ---------------------------------------------------------
    embedding_backend: Literal["ollama", "huggingface"] = Field(
        "ollama", description="Embedding provider: ollama (no PyTorch) or huggingface")
    embedding_model: str = Field(
        "nomic-embed-text", description="Embedding model name; changing it requires an index rebuild")
    embedding_prefixes: Literal["auto", "off"] = Field(
        "auto", description="Apply the task prefixes the embedding model expects (rebuild after changing)")

    # --- LLM (defaults sized for a 2-core laptop CPU with no GPU) ------------
    llm_model: str = Field("qwen2.5:0.5b", description="Ollama model that writes answers")
    ollama_base_url: str = Field(
        "",
        description="Base URL of the Ollama chat/embedding service "
                    "(e.g. http://ollama.internal:11434); empty uses the client default")
    ollama_api_key: str = Field("", description="Bearer token for a protected Ollama endpoint")
    ollama_connect_timeout: int = Field(10, ge=1, le=120, description="Seconds to establish an Ollama connection")
    ollama_keep_alive: str = Field("30m", description="How long Ollama keeps the model in memory")
    ollama_max_concurrency: int = Field(1, ge=1, le=64, description="Maximum simultaneous Ollama operations")
    ollama_queue_timeout: int = Field(5, ge=0, le=300, description="Seconds to wait for an Ollama concurrency slot")
    llm_num_ctx: int = Field(2048, ge=512, description="Context window in tokens (prompt + passages + answer)")
    llm_num_predict: int = Field(200, ge=16, description="Maximum answer length in tokens (the prompt asks for 60 words)")
    llm_temperature: float = Field(0.3, ge=0.0, le=2.0, description="Sampling temperature; low keeps answers close to sources")
    llm_timeout: int = Field(300, ge=1, description="Seconds to wait for Ollama before giving up")
    llm_reasoning: bool = Field(False, description="Qwen3 thinking mode; very slow on CPU")
    answer_time_budget: int = Field(
        15, ge=0, le=600,
        description="Seconds a streamed answer may take: once reached, the answer ends at its last "
                    "checked sentence (0 disables; the hard limit stays VET_LLM_TIMEOUT)")

    # --- Retrieval ------------------------------------------------------------
    retriever_k: int = Field(5, ge=1, le=50, description="Passages sent to the model per question")
    retrieval_candidates: int = Field(20, ge=1, description="Candidates per search (vector, BM25) before fusion")
    rrf_k: int = Field(60, ge=1, description="Reciprocal Rank Fusion constant")
    use_reranker: bool = Field(False, description="Cross-encoder re-ranking (needs sentence-transformers and a cached model)")
    cache_max: int = Field(128, ge=0, description="Cached answers kept in memory")
    cache_ttl: int = Field(3600, ge=0, description="Seconds a cached answer stays valid")
    context_tokens: int = Field(
        240, ge=0, le=4000,
        description="Passage tokens sent to the model per question; each passage is cut to the part "
                    "that matches the question (0 sends whole passages)")
    semantic_cache_threshold: float = Field(
        0.95, ge=0.0, le=1.0,
        description="Cosine similarity at which a reworded question reuses a cached answer (1 disables)")
    prepared_answers_path: str = Field(
        "", description="Answers prepared offline by scripts/prepare_answers.py (default: in the index folder)")
    prepared_answer_threshold: float = Field(
        0.92, ge=0.0, le=1.0,
        description="Cosine similarity at which a question is answered from the prepared answers (1 disables)")

    # --- Ingestion (developer machine) ------------------------------------------
    raw_dir: str = Field("data/raw_notes", description="Source documents for full rebuilds")
    chunk_size: int = Field(600, ge=100, description="Characters per chunk; rebuild after changing")
    chunk_overlap: int = Field(100, ge=0, description="Characters shared between neighbouring chunks")
    staging_dir: str = Field("data/staging", description="Harvested and staged JSON records")
    whitelist_path: str = Field("data/whitelist.json", description="Approved web domains by tier")
    source_catalog_path: str = Field("data/source_metadata.json", description="Reviewed provenance for raw notes")
    ingest_cache_dir: str = Field("data/cache", description="OCR text, converted legacy files and embedding cache")
    ocr_min_confidence: float = Field(70.0, ge=0, le=100, description="Minimum Tesseract confidence for an OCR'd page")
    offline_only: bool = Field(True, description="Never let the embedding fallback reach the network")

    # --- Knowledge patches ------------------------------------------------------
    patches_dir: str = Field("data/patches", description="Where created patches are written")
    backups_dir: str = Field("data/backups", description="Index backups made before replacing it")
    update_log_path: str = Field("data/update_log.json", description="Durable record of applied knowledge releases")
    admin_token: str = Field("", description="Enables developer routes (send as X-Admin-Token); keep secret")
    patch_public_key_path: str = Field(
        "data/patch_signing_public.pem", description="Ed25519 public key that patches must verify against")
    patch_signing_key: str = Field(
        default_factory=_default_signing_key, description="Ed25519 private key used to sign patches")
    allow_unsigned_patches: bool = Field(False, description="Accept unsigned patches when no key is installed (dev only)")
    max_patch_bytes: int = Field(20 * 1024**3, ge=1, description="Largest uncompressed patch accepted")
    max_patch_upload_bytes: int = Field(8 * 1024**3, ge=1, description="Largest patch upload through the API")
    backup_keep: int = Field(3, ge=1, le=100, description="Index backups kept after a successful swap (oldest deleted)")
    max_index_mb: int = Field(2048, ge=1, description="Largest index (MB) a rebuild or patch may install")
    max_index_chunks: int = Field(100_000, ge=1, description="Most chunks a rebuild or patch may install")

    # --- Sessions -----------------------------------------------------------------
    max_history: int = Field(10, ge=0, description="Messages remembered per conversation")
    max_sessions: int = Field(200, ge=1, description="Conversations kept in memory")
    session_ttl: int = Field(7200, ge=60, description="Seconds before an idle conversation is forgotten")

    # --- Accounts ---------------------------------------------------------------
    auth_mode: Literal["off", "auto", "required"] = Field(
        "auto", description="off: anonymous single-user; auto: require auth once an account exists; required: always")
    local_state_db: str = Field("data/state/vet_local.db", description="Local SQLite database (accounts, outbox)")
    auth_cookie_name: str = Field("vet_session", description="HttpOnly session cookie name")
    auth_session_hours: int = Field(12, ge=1, le=720, description="Lifetime of a local sign-in session")
    auth_cookie_secure: Literal["auto", "always", "never"] = Field(
        "auto", description="Secure cookie flag: auto (HTTPS only), always, or never (localhost development)")
    min_password_length: int = Field(12, ge=8, le=128, description="Minimum local password length")
    email_delivery: Literal["local", "disabled", "smtp", "nodemailer"] = Field(
        "local", description=(
            "How verification and recovery reach users. local (offline default): an administrator "
            "verifies new accounts and hands out reset codes in the app; disabled: same as local; "
            "smtp/nodemailer: send email (needs a network connection)"))
    account_public_url: str = Field("", description="Public HTTPS base URL used in account links")
    smtp_host: str = Field("", description="SMTP submission host")
    smtp_port: int = Field(587, ge=1, le=65535, description="SMTP submission port")
    smtp_username: str = Field("", description="SMTP authentication username")
    smtp_password: str = Field("", description="SMTP authentication password")
    smtp_from: str = Field("", description="Verified sender address for account email")
    smtp_timeout: int = Field(10, ge=1, le=120, description="SMTP connection and response timeout")
    smtp_starttls: bool = Field(True, description="Require STARTTLS before SMTP credentials or content")
    nodemailer_url: str = Field(
        "http://127.0.0.1:3001", description="Local Nodemailer sidecar URL")
    nodemailer_token: str = Field("", description="Shared secret used to authenticate to the Nodemailer sidecar")
    nodemailer_timeout: int = Field(
        10, ge=1, le=120, description="Seconds to wait for the local Nodemailer sidecar")

    # --- Sync (local client) ----------------------------------------------------
    sync_enabled: bool = Field(True, description="Upload quiz attempts and bookmarks when a device is enrolled")
    sync_url: str = Field("", description="Base URL of the sync server; empty disables cloud sync")
    sync_timeout: int = Field(10, ge=1, description="Seconds to wait for the sync server")
    sync_interval: int = Field(300, ge=10, description="Seconds between background upload attempts")
    sync_batch_size: int = Field(100, ge=1, le=500, description="Events sent per upload request")
    sync_max_backoff: int = Field(900, ge=10, description="Cap in seconds for retry backoff")
    sync_allow_insecure: bool = Field(False, description="Allow plain HTTP to a non-local sync server (tests only)")
    sync_device_token_file: str = Field(
        "data/state/sync_device_token",
        description="File holding the enrolled device token (chmod 600, never served to browsers)")
    chat_sync_opt_in: bool = Field(False, description="Upload chat history; separate explicit opt-in")
    retention_chat_days: int = Field(180, ge=1, description="Days stored chat history is kept")
    retention_audit_days: int = Field(365, ge=1, description="Days audit-log entries are kept")
    retention_outbox_days: int = Field(
        30, ge=1, description="Days outbox rows are kept after the sync server acknowledged them")
    maintenance_interval: int = Field(
        86400, ge=60, description="Seconds between purges of expired sessions, tokens and old records")
    dev_echo_tokens: bool = Field(
        False, description="Removed: returning verification/recovery tokens in API responses is refused in every profile")

    # --- Knowledge sync ---------------------------------------------------------
    knowledge_channel: str = Field("stable", description="Knowledge release channel to follow")
    knowledge_check_interval: int = Field(21600, ge=60, description="Seconds between knowledge update checks")
    knowledge_sync_url: str = Field(
        "", description="Base URL for signed knowledge manifests; empty disables remote checks")
    knowledge_manifest_url: str = Field(
        "", description="Full URL of the signed release manifest (overrides knowledge_sync_url)")
    knowledge_auto_apply: bool = Field(
        False, description="Download and apply newer signed knowledge releases automatically")

    # --- API ----------------------------------------------------------------------
    deployment_profile: Literal["desktop", "cloud"] = Field(
        "desktop", description=(
            "desktop (default): fully offline on one PC. cloud: ONLINE MODE, not offline: opt-in "
            "hosted deployment that needs a remote HTTPS Ollama and SMTP, and enforces production security"))
    api_host: str = Field("127.0.0.1", description="Bind address; 0.0.0.0 serves a classroom LAN")
    api_port: int = Field(
        default_factory=lambda: int(os.environ.get("PORT", "8000")),
        ge=1, le=65535, description="HTTP port (defaults to the hosting platform's PORT)")
    api_reload: bool = Field(False, description="Auto-reload on code changes (development)")
    cors_origins: Optional[str] = Field(
        None, description="Comma-separated allowed origins (default: localhost on the API port)")
    rate_limit_per_minute: int = Field(20, ge=0, description="Questions per client per minute (0 disables)")
    max_question_chars: int = Field(1000, ge=10, description="Longest question accepted")

    # --- Logging ------------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field("INFO", description="Log verbosity")
    log_format: Literal["text", "json"] = Field("text", description="text for people, json for tools")

    @field_validator("auth_cookie_secure", "auth_mode", mode="before")
    @classmethod
    def _lower_auth(cls, value):
        return value.lower() if isinstance(value, str) else value

    @field_validator("embedding_prefixes", "log_format", mode="before")
    @classmethod
    def _lower(cls, value):
        return value.lower() if isinstance(value, str) else value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, value):
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_relations(self):
        if self.retrieval_candidates < self.retriever_k:
            raise ValueError(f"VET_RETRIEVAL_CANDIDATES ({self.retrieval_candidates}) must be "
                             f">= VET_RETRIEVER_K ({self.retriever_k})")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(f"VET_CHUNK_OVERLAP ({self.chunk_overlap}) must be < "
                             f"VET_CHUNK_SIZE ({self.chunk_size})")
        if self.dev_echo_tokens:
            raise ValueError(
                "Development token echo (VET_DEV_ECHO_TOKENS) is disabled in every profile: it hands "
                "verification and recovery codes to whoever calls the API. Remove the setting; offline "
                "installs verify accounts through an administrator (VET_EMAIL_DELIVERY=local)")
        if self.email_delivery in {"smtp", "nodemailer"}:
            if not self.smtp_host or not self.smtp_from:
                raise ValueError("VET_SMTP_HOST and VET_SMTP_FROM are required for email delivery")
            if bool(self.smtp_username) != bool(self.smtp_password):
                raise ValueError("VET_SMTP_USERNAME and VET_SMTP_PASSWORD must be set together")
            if not self.account_public_url:
                raise ValueError("VET_ACCOUNT_PUBLIC_URL is required for email delivery")
        if self.email_delivery == "nodemailer":
            parsed = urlparse(self.nodemailer_url)
            if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.path not in {"", "/"}:
                raise ValueError("VET_NODEMAILER_URL must be a localhost HTTP URL")
            if len(self.nodemailer_token) < 32:
                raise ValueError("VET_NODEMAILER_TOKEN must contain at least 32 characters")
            if not self.smtp_starttls and self.smtp_port != 465:
                raise ValueError("VET_SMTP_STARTTLS must be enabled unless VET_SMTP_PORT is 465")
        if self.deployment_profile == "desktop":
            # Ollama serves models tagged "cloud" (e.g. "kimi-k3:cloud") from a
            # remote server; that would silently break offline operation.
            for name, model in (("VET_LLM_MODEL", self.llm_model), ("VET_EMBEDDING_MODEL", self.embedding_model)):
                if ":" in model and model.rsplit(":", 1)[1].lower().endswith("cloud"):
                    raise ValueError(f"{name}={model} is an Ollama cloud model; the desktop profile is offline-only")
        if self.cors_origins is None:
            self.cors_origins = f"http://localhost:{self.api_port},http://127.0.0.1:{self.api_port}"
        for name, value in (("VET_SYNC_URL", self.sync_url),
                            ("VET_KNOWLEDGE_SYNC_URL", self.knowledge_sync_url),
                            ("VET_KNOWLEDGE_MANIFEST_URL", self.knowledge_manifest_url)):
            if value and not self._url_is_safe(value):
                raise ValueError(
                    f"{name} must use https:// (plain http is only allowed for localhost or "
                    "with VET_SYNC_ALLOW_INSECURE=1 in tests)")
        if self.deployment_profile == "cloud":
            origins = [origin.strip() for origin in (self.cors_origins or "").split(",") if origin.strip()]
            if self.auth_mode != "required":
                raise ValueError("VET_AUTH_MODE must be 'required' in the cloud profile")
            # Public bind is required behind the cloud platform's ingress.
            if self.api_host != "0.0.0.0" or self.api_reload:  # nosec B104
                raise ValueError("Cloud profile requires VET_API_HOST=0.0.0.0 and VET_API_RELOAD=0")
            if self.auth_cookie_secure != "always":
                raise ValueError("VET_AUTH_COOKIE_SECURE must be 'always' in the cloud profile")
            if not origins or any(origin == "*" or not origin.startswith("https://") for origin in origins):
                raise ValueError("VET_CORS_ORIGINS must contain explicit https:// origins in the cloud profile")
            if len(self.admin_token) < 32:
                raise ValueError("VET_ADMIN_TOKEN must contain at least 32 characters in the cloud profile")
            if self.dev_echo_tokens or self.allow_unsigned_patches or self.sync_allow_insecure:
                raise ValueError(
                    "Development token echo, unsigned patches, and insecure sync are disabled in the cloud profile")
            if (self.email_delivery != "smtp" or not self.smtp_host or not self.smtp_from
                    or not self.account_public_url.startswith("https://") or not self.smtp_starttls):
                raise ValueError(
                    "Cloud profile requires SMTP delivery, sender, HTTPS account URL, and STARTTLS")
            if bool(self.smtp_username) != bool(self.smtp_password):
                raise ValueError("VET_SMTP_USERNAME and VET_SMTP_PASSWORD must be set together")
            if not self.ollama_base_url.startswith("https://") or not self.ollama_api_key:
                raise ValueError("Cloud profile requires an HTTPS Ollama URL and VET_OLLAMA_API_KEY")
        return self

    def _url_is_safe(self, url: str) -> bool:
        parsed = urlparse(url)
        if parsed.username or parsed.password:
            return False
        if parsed.scheme == "https":
            return True
        if parsed.scheme != "http":
            return False
        if parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
            return True
        return self.sync_allow_insecure


def env_name(field: str) -> str:
    return ENV_PREFIX + field.upper()


def _dotenv_names(env_file: Optional[str]) -> dict:
    if not env_file or not os.path.isfile(env_file):
        return {}
    from dotenv import dotenv_values
    return {k: v for k, v in dotenv_values(env_file).items() if k}


def unknown_variables(environ=None, env_file: Optional[str] = ENV_FILE) -> dict:
    """Map unknown VET_* names (environment or .env) to a suggested correct name."""
    known = {env_name(f) for f in Settings.model_fields}
    names = [n for n in list(environ if environ is not None else os.environ) + list(_dotenv_names(env_file))
             if n.startswith(ENV_PREFIX)]
    return {n: (difflib.get_close_matches(n, known, n=1) or [None])[0] for n in names if n not in known}


def warn_unknown_variables(environ=None, env_file: Optional[str] = ENV_FILE) -> None:
    for name, suggestion in unknown_variables(environ, env_file).items():
        hint = f" — did you mean {suggestion}?" if suggestion else ""
        logger.warning("Unknown setting %s is ignored%s", name, hint)


def load_settings(env_file: Optional[str] = ENV_FILE, **overrides) -> Settings:
    """Build Settings, turning validation errors into messages that name VET_* variables."""
    try:
        return Settings(_env_file=env_file, **overrides)  # type: ignore[call-arg]
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            field = str(err["loc"][0]) if err["loc"] else ""
            name = env_name(field) if field else "settings"
            lines.append(f"{name}: {err['msg'].removeprefix('Value error, ')}")
        raise ValueError("Invalid configuration:\n  " + "\n  ".join(lines)) from None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def describe(settings: Settings, environ=None, env_file: Optional[str] = ENV_FILE) -> list:
    """Rows of (variable, value, source) with secrets masked."""
    environ = os.environ if environ is None else environ
    dotenv = _dotenv_names(env_file)
    rows = []
    for field in Settings.model_fields:
        name = env_name(field)
        value = getattr(settings, field)
        if field in {"admin_token", "smtp_password", "nodemailer_token", "ollama_api_key"}:
            value = "(set)" if value else "(not set)"
        source = "environment" if name in environ else ".env" if name in dotenv else "default"
        rows.append((name, str(value), source))
    return rows


def env_example() -> str:
    """A documented .env template with every setting commented out at its default."""
    lines = ["# Vet AI Tutor settings. Copy to .env and uncomment what you change.",
             "# Environment variables override this file. Generated by:",
             "#   python -m vet_ai_tutor.config --env-example > .env.example", ""]
    for field, info in Settings.model_fields.items():
        default = "" if field in {"patch_signing_key", "cors_origins", "admin_token", "api_port"} else info.get_default(
            call_default_factory=False)
        if isinstance(default, bool):
            default = "1" if default else "0"
        lines.append(f"# {info.description}")
        lines.append(f"# {env_name(field)}={default}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level constants (existing imports use these)
# ---------------------------------------------------------------------------
settings = get_settings()

VECTOR_BACKEND = settings.vector_backend
VECTOR_PATH = settings.vector_path
ALLOW_FAISS_DESERIALIZATION = settings.allow_faiss_deserialization
EMBEDDING_BACKEND = settings.embedding_backend
EMBEDDING_MODEL = settings.embedding_model
EMBEDDING_PREFIXES = settings.embedding_prefixes
LLM_MODEL = settings.llm_model
OLLAMA_BASE_URL = settings.ollama_base_url
OLLAMA_API_KEY = settings.ollama_api_key
OLLAMA_CONNECT_TIMEOUT = settings.ollama_connect_timeout
OLLAMA_MAX_CONCURRENCY = settings.ollama_max_concurrency
OLLAMA_QUEUE_TIMEOUT = settings.ollama_queue_timeout
OLLAMA_KEEP_ALIVE = settings.ollama_keep_alive
LLM_NUM_CTX = settings.llm_num_ctx
LLM_NUM_PREDICT = settings.llm_num_predict
LLM_TEMPERATURE = settings.llm_temperature
LLM_TIMEOUT = settings.llm_timeout
LLM_REASONING = settings.llm_reasoning
ANSWER_TIME_BUDGET = settings.answer_time_budget
RETRIEVER_K = settings.retriever_k
RETRIEVAL_CANDIDATES = settings.retrieval_candidates
RRF_K = settings.rrf_k
USE_RERANKER = settings.use_reranker
CACHE_MAX = settings.cache_max
CACHE_TTL = settings.cache_ttl
CONTEXT_TOKENS = settings.context_tokens
SEMANTIC_CACHE_THRESHOLD = settings.semantic_cache_threshold
PREPARED_ANSWERS_PATH = settings.prepared_answers_path
PREPARED_ANSWER_THRESHOLD = settings.prepared_answer_threshold
RAW_DIR = settings.raw_dir
CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap
STAGING_DIR = settings.staging_dir
WHITELIST_PATH = settings.whitelist_path
SOURCE_CATALOG_PATH = settings.source_catalog_path
INGEST_CACHE_DIR = settings.ingest_cache_dir
OCR_MIN_CONFIDENCE = settings.ocr_min_confidence
OFFLINE_ONLY = settings.offline_only
PATCHES_DIR = settings.patches_dir
BACKUPS_DIR = settings.backups_dir
UPDATE_LOG_PATH = settings.update_log_path
ADMIN_TOKEN = settings.admin_token
PATCH_PUBLIC_KEY_PATH = settings.patch_public_key_path
PATCH_SIGNING_KEY_PATH = settings.patch_signing_key
ALLOW_UNSIGNED_PATCHES = settings.allow_unsigned_patches
LOCAL_STATE_DB = settings.local_state_db
MAX_PATCH_BYTES = settings.max_patch_bytes
MAX_PATCH_UPLOAD_BYTES = settings.max_patch_upload_bytes
BACKUP_KEEP = settings.backup_keep
MAX_INDEX_MB = settings.max_index_mb
MAX_INDEX_CHUNKS = settings.max_index_chunks
MAX_HISTORY = settings.max_history
MAX_SESSIONS = settings.max_sessions
SESSION_TTL = settings.session_ttl
API_HOST = settings.api_host
API_PORT = settings.api_port
API_RELOAD = settings.api_reload
API_CORS_ORIGINS: str = settings.cors_origins or ""
RATE_LIMIT_PER_MINUTE = settings.rate_limit_per_minute
MAX_QUESTION_CHARS = settings.max_question_chars
LOG_LEVEL = settings.log_level
LOG_FORMAT = settings.log_format

# Fixed values (not configurable)
SKIP_EXTENSIONS = {
    ".bak", ".jpg", ".jpeg", ".png", ".gif", ".bmp",
    ".zip", ".rar", ".mp4", ".mp3", ".wav",
}
SOURCE_TIERS = {"tier_1", "tier_2", "tier_3", "unverified"}
SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf", ".docx": "docx", ".doc": "doc",
    ".pptx": "pptx", ".pptm": "pptx", ".ppt": "ppt",
    ".txt": "txt", ".json": "json", ".csv": "csv", ".md": "markdown",
}

warn_unknown_variables()


def _main(argv=None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Show Vet AI Tutor settings.")
    parser.add_argument("--env-example", action="store_true", help="print a documented .env template")
    args = parser.parse_args(argv)
    if args.env_example:
        print(env_example())
        return
    rows = describe(settings)
    width = max(len(r[0]) for r in rows)
    for name, value, source in rows:
        print(f"{name:<{width}}  {value:<40}  [{source}]")
    for name, suggestion in unknown_variables().items():
        print(f"WARNING: unknown {name}" + (f" (did you mean {suggestion}?)" if suggestion else ""),
              file=sys.stderr)


if __name__ == "__main__":
    _main()
