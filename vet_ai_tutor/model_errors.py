class ModelUnavailableError(RuntimeError):
    """The configured Ollama endpoint or model cannot serve the request."""


class ModelBusyError(RuntimeError):
    """The configured Ollama concurrency limit is saturated."""
