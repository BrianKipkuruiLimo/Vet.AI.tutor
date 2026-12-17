"""Package marker for vet_ai_tutor."""
import os

# Offline guarantee: disable Chroma's anonymous usage telemetry before any
# submodule can import chromadb. Every entry point (API, scripts, dashboard)
# imports this package first, so the setting never depends on import order.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

__all__ = ["core", "llm_adapter", "config", "api"]
