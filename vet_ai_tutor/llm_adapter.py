import logging
import re
import threading
from contextlib import contextmanager
from typing import Any, Callable

import httpx
from ollama import RequestError, ResponseError

from vet_ai_tutor.config import (
    LLM_MODEL, LLM_NUM_CTX, LLM_NUM_PREDICT, LLM_REASONING,
    LLM_TEMPERATURE, LLM_TIMEOUT, OLLAMA_API_KEY, OLLAMA_BASE_URL,
    OLLAMA_CONNECT_TIMEOUT, OLLAMA_KEEP_ALIVE, OLLAMA_MAX_CONCURRENCY, OLLAMA_QUEUE_TIMEOUT,
)
from vet_ai_tutor.model_errors import ModelBusyError, ModelUnavailableError

logger = logging.getLogger(__name__)

# Model families that emit <think> blocks and accept Ollama's `think` option.
_THINKING_FAMILIES = ("qwen3", "deepseek-r1", "magistral")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_MODEL_SLOTS = threading.BoundedSemaphore(OLLAMA_MAX_CONCURRENCY)


@contextmanager
def model_slot(timeout: float | None = None):
    """Hold one of the Ollama concurrency slots; `timeout` overrides the queue wait."""
    if not _MODEL_SLOTS.acquire(timeout=OLLAMA_QUEUE_TIMEOUT if timeout is None else timeout):
        raise ModelBusyError("Ollama is busy; retry the request shortly.")
    try:
        yield
    finally:
        _MODEL_SLOTS.release()


def supports_thinking(model: str) -> bool:
    return model.lower().startswith(_THINKING_FAMILIES)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from a model response."""
    return _THINK_BLOCK_RE.sub("", text)


def run_model_call(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        with model_slot():
            return call(*args, **kwargs)
    except (httpx.HTTPError, RequestError, ResponseError) as exc:
        raise ModelUnavailableError("The configured Ollama service is unavailable.") from exc


def ollama_client_kwargs() -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else {}
    return {
        "timeout": httpx.Timeout(timeout=LLM_TIMEOUT, connect=OLLAMA_CONNECT_TIMEOUT),
        "headers": headers,
    }


class OllamaAdapter:
    """Adapter that normalizes different Ollama LLM wrappers to an `invoke(prompt)` API."""
    def __init__(self, llm):
        self._llm = llm

    def invoke(self, prompt: str) -> str:
        try:
            with model_slot():
                return strip_thinking(str(self._llm.invoke(prompt)))
        except (httpx.HTTPError, RequestError, ResponseError) as exc:
            raise ModelUnavailableError("The configured Ollama service is unavailable.") from exc

    def invoke_if_idle(self, prompt: str) -> str:
        """Run only if a model slot is free right now (best-effort work such as
        follow-up suggestions); raises ModelBusyError instead of queueing, so it
        never delays or crowds out a real question."""
        try:
            with model_slot(timeout=0):
                return strip_thinking(str(self._llm.invoke(prompt)))
        except (httpx.HTTPError, RequestError, ResponseError) as exc:
            raise ModelUnavailableError("The configured Ollama service is unavailable.") from exc

    def stream(self, prompt: str):
        """Yield tokens one at a time for streaming UX, hiding any <think> block."""
        try:
            with model_slot():
                if not hasattr(self._llm, "stream"):
                    yield strip_thinking(str(self._llm.invoke(prompt)))
                    return
                pending = ""
                thinking = None
                for chunk in self._llm.stream(prompt):
                    chunk = str(chunk)
                    if thinking is False:
                        yield chunk
                        continue
                    pending += chunk
                    if thinking is None:
                        stripped = pending.lstrip()
                        if "<think>".startswith(stripped) and len(stripped) < len("<think>"):
                            continue
                        thinking = stripped.startswith("<think>")
                        if not thinking:
                            yield pending
                            pending = ""
                            continue
                    end = pending.find("</think>")
                    if end != -1:
                        thinking = False
                        rest = pending[end + len("</think>"):].lstrip()
                        pending = ""
                        if rest:
                            yield rest
                if thinking is None and pending:
                    yield pending
        except (httpx.HTTPError, RequestError, ResponseError) as exc:
            raise ModelUnavailableError("The configured Ollama service is unavailable.") from exc

    def health_check(self) -> None:
        model = getattr(self._llm, "model", None)
        if not model:
            raise ModelUnavailableError("The configured Ollama model is missing.")
        try:
            with model_slot():
                self._llm._client.show(model)
        except (httpx.HTTPError, RequestError, ResponseError) as exc:
            raise ModelUnavailableError("The configured Ollama service is unavailable.") from exc

    def warm_up(self) -> None:
        """Load the model into Ollama's memory without generating any tokens."""
        model = getattr(self._llm, "model", None)
        if not model:
            return
        try:
            with model_slot():
                self._llm._client.generate(model=model, prompt="",
                                           keep_alive=getattr(self._llm, "keep_alive", None))
        except (httpx.HTTPError, ResponseError) as exc:
            logger.warning("Ollama model warm-up failed: %s", type(exc).__name__)
            raise ModelUnavailableError("The configured Ollama service is unavailable.") from exc


def build_llm(model: str = LLM_MODEL, **overrides) -> OllamaAdapter:
    """Create the configured Ollama LLM wrapped in an OllamaAdapter."""
    from langchain_ollama import OllamaLLM

    params: dict[str, Any] = {
        "model": model,
        "num_ctx": LLM_NUM_CTX,
        "num_predict": LLM_NUM_PREDICT,
        "temperature": LLM_TEMPERATURE,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "client_kwargs": ollama_client_kwargs(),
    }
    if OLLAMA_BASE_URL:
        params["base_url"] = OLLAMA_BASE_URL
    if supports_thinking(model):
        params["reasoning"] = LLM_REASONING
    params.update(overrides)
    return OllamaAdapter(OllamaLLM(**params))
