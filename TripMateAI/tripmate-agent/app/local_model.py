"""Configurable hosted or local model inference for the TripMate agent."""

import importlib.util
import json
import os
import queue
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen3-1.7B-Q8_0.gguf"
MIN_MODEL_BYTES = 1_000_000_000


class LocalModelUnavailable(RuntimeError):
    """Raised when the configured AI provider cannot be used."""


def _provider() -> str:
    return os.getenv("TRIPMATE_AI_PROVIDER", "local").strip().casefold()


def _hosted_api_key() -> str:
    return (
        os.getenv("TRIPMATE_AI_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )


def _hosted_model() -> str:
    return (
        os.getenv("TRIPMATE_AI_MODEL", "").strip()
        or os.getenv("GEMINI_MODEL", "").strip()
        or "gpt-4o-mini"
    )


def _hosted_base_url() -> str:
    configured_url = os.getenv("TRIPMATE_AI_BASE_URL", "").strip()
    if configured_url:
        return configured_url
    if os.getenv("GEMINI_API_KEY", "").strip() and not os.getenv("TRIPMATE_AI_API_KEY", "").strip():
        return "https://generativelanguage.googleapis.com/v1beta/openai"
    return "https://api.openai.com/v1"


def _hosted_model_status() -> dict[str, Any]:
    api_key = _hosted_api_key()
    endpoint = _hosted_base_url()
    parsed = urlparse(endpoint)
    is_loopback = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme != "https" and not (parsed.scheme == "http" and is_loopback):
        state = "invalid_endpoint"
        detail = "The hosted AI endpoint must use HTTPS (HTTP is allowed only for localhost)."
    elif not parsed.netloc or parsed.username or parsed.password:
        state = "invalid_endpoint"
        detail = "Set TRIPMATE_AI_BASE_URL to a valid OpenAI-compatible API base URL."
    elif not api_key:
        state = "api_key_missing"
        detail = "Set TRIPMATE_AI_API_KEY or GEMINI_API_KEY in the agent's local .env file."
    else:
        state = "ready"
        detail = "OpenAI-compatible hosted AI is configured."
    return {
        "state": state,
        "runtime": "OpenAI-compatible API",
        "model": _hosted_model(),
        "remote_inference": True,
        "detail": detail,
    }


def configured_model_path() -> Path:
    value = os.getenv("TRIPMATE_MODEL_PATH", "").strip()
    path = Path(value) if value else Path("models") / DEFAULT_MODEL
    return path if path.is_absolute() else _ROOT / path


def model_status() -> dict[str, Any]:
    provider = _provider()
    if provider == "openai_compatible":
        return _hosted_model_status()
    if provider != "local":
        return {
            "state": "invalid_provider",
            "runtime": provider,
            "model": "",
            "remote_inference": False,
            "detail": "TRIPMATE_AI_PROVIDER must be 'local' or 'openai_compatible'.",
        }
    path = configured_model_path()
    has_runtime = importlib.util.find_spec("llama_cpp") is not None
    if not has_runtime:
        state = "runtime_missing"
        detail = "Install llama-cpp-python from the local setup instructions."
    elif not path.is_file():
        state = "model_missing"
        detail = f"Download the configured GGUF model to {path}."
    elif path.stat().st_size < MIN_MODEL_BYTES:
        state = "model_incomplete"
        detail = f"The configured model file is incomplete. Download the full GGUF model to {path}."
    else:
        state = "ready"
        detail = "Local CPU model is configured."
    return {
        "state": state,
        "runtime": "llama.cpp",
        "model": "Qwen3-1.7B-Q8_0",
        "model_path": str(path),
        "remote_inference": False,
        "detail": detail,
    }


def _generate_hosted_reply(system_prompt: str, user_prompt: str, max_tokens: int) -> str:
    status = _hosted_model_status()
    if status["state"] != "ready":
        raise LocalModelUnavailable(status["detail"])
    endpoint = _hosted_base_url().rstrip("/")
    if not endpoint.endswith(("/v1", "/openai")):
        endpoint += "/v1"
    request = Request(
        endpoint + "/chat/completions",
        data=json.dumps({
            "model": status["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.4,
            "max_tokens": max(1, min(max_tokens, 1000)),
        }).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_hosted_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    timeout_seconds = max(5, min(90, float(os.getenv("TRIPMATE_AI_TIMEOUT_SECONDS", "30"))))
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise LocalModelUnavailable(
            f"The hosted AI provider returned HTTP {error.code}."
        ) from error
    except (OSError, URLError) as error:
        raise LocalModelUnavailable("The hosted AI provider could not be reached in time.") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LocalModelUnavailable("The hosted AI provider returned an invalid response.") from error

    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise LocalModelUnavailable("The hosted AI provider returned an invalid response.") from error
    if not isinstance(content, str) or not content.strip():
        raise LocalModelUnavailable("The hosted AI provider returned an empty response.")
    return content.strip()


def google_search_grounding_available() -> bool:
    """Return whether the configured Gemini provider can use Google Search."""
    return (
        _provider() == "openai_compatible"
        and bool(_hosted_api_key())
        and urlparse(_hosted_base_url()).hostname == "generativelanguage.googleapis.com"
        and _hosted_model().casefold().startswith("gemini-")
    )


def google_grounded_search(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Run a general web search through Gemini's Google Search grounding tool."""
    if not google_search_grounding_available():
        return []
    query = query.strip()
    if not query:
        return []
    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        data=json.dumps({
            "model": _hosted_model(),
            "input": (
                f"Search the web for this travel question: {query}\n"
                "Return a concise factual summary with citations from the search results."
            ),
            "tools": [{"type": "google_search"}],
        }).encode("utf-8"),
        headers={
            "x-goog-api-key": _hosted_api_key(),
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Api-Revision": "2026-05-20",
        },
        method="POST",
    )
    timeout_seconds = max(5, min(90, float(os.getenv("TRIPMATE_AI_TIMEOUT_SECONDS", "30"))))
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = (
            "Gemini Google Search grounding quota is exhausted (HTTP 429)."
            if error.code == 429
            else f"Gemini Google Search grounding returned HTTP {error.code}."
        )
        raise LocalModelUnavailable(detail) from error
    except (OSError, URLError) as error:
        raise LocalModelUnavailable(
            "Gemini Google Search grounding could not be reached in time."
        ) from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LocalModelUnavailable(
            "Gemini Google Search grounding returned an invalid response."
        ) from error

    if not isinstance(result, dict) or not isinstance(result.get("steps"), list):
        raise LocalModelUnavailable(
            "Gemini Google Search grounding returned an invalid response."
        )
    citations: list[dict[str, str]] = []
    for step in result.get("steps", []):
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        for block in step.get("content", []):
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            text = block.get("text", "")
            if not isinstance(text, str):
                continue
            annotations = block.get("annotations", [])
            if not isinstance(annotations, list):
                continue
            for annotation in annotations:
                if not isinstance(annotation, dict) or annotation.get("type") != "url_citation":
                    continue
                url = annotation.get("url", "")
                parsed = urlparse(url) if isinstance(url, str) else None
                if (
                    parsed is None or parsed.scheme != "https" or not parsed.netloc
                    or parsed.username or parsed.password
                ):
                    continue
                try:
                    start = max(0, int(annotation.get("start_index", 0)))
                    end = min(len(text), int(annotation.get("end_index", len(text))))
                except (TypeError, ValueError):
                    start, end = 0, len(text)
                citations.append({
                    "title": str(annotation.get("title") or parsed.netloc)[:300],
                    "url": url,
                    "snippet": (text[start:end] or text)[:1000],
                })

    unique_results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for citation in citations:
        if citation["url"] in seen_urls:
            continue
        seen_urls.add(citation["url"])
        unique_results.append(citation)
        if len(unique_results) >= max(1, min(limit, 5)):
            break
    return unique_results


@lru_cache(maxsize=1)
def _load_model(path_value: str, context_size: int, threads: int) -> Any:
    path = Path(path_value)
    if not path.is_file():
        raise LocalModelUnavailable(f"Local model file is missing: {path}")
    try:
        from llama_cpp import Llama
    except ImportError as error:
        raise LocalModelUnavailable(
            "llama-cpp-python is not installed. Follow the local setup instructions."
        ) from error
    return Llama(
        model_path=str(path),
        n_ctx=context_size,
        n_threads=threads,
        n_gpu_layers=0,
        verbose=False,
    )


def generate_local_reply(
    system_prompt: str, user_prompt: str, *, max_tokens: int = 500,
) -> str:
    status = model_status()
    if status["state"] != "ready":
        raise LocalModelUnavailable(status["detail"])
    if _provider() == "openai_compatible":
        return _generate_hosted_reply(system_prompt, user_prompt, max_tokens)
    result_queue: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def generate() -> None:
        try:
            context_size = max(2048, min(4096, int(os.getenv("TRIPMATE_CONTEXT_TOKENS", "3072"))))
            default_threads = min(4, os.cpu_count() or 1)
            threads = max(1, min(8, int(os.getenv("TRIPMATE_MODEL_THREADS", str(default_threads)))))
            model = _load_model(str(configured_model_path()), context_size, threads)
            response = model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                min_p=0.0,
                presence_penalty=1.5,
                repeat_penalty=1.1,
                max_tokens=max(1, min(max_tokens, 1000)),
            )
            try:
                content = response["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as error:
                raise LocalModelUnavailable("The local model returned an invalid response.") from error
            if not isinstance(content, str) or not content.strip():
                raise LocalModelUnavailable("The local model returned an empty response.")
            result_queue.put((True, content.strip()))
        except Exception as error:
            result_queue.put((False, error))

    worker = threading.Thread(target=generate, daemon=True)
    worker.start()
    timeout_seconds = max(5, min(120, float(os.getenv("TRIPMATE_MODEL_TIMEOUT_SECONDS", "30"))))
    try:
        succeeded, value = result_queue.get(timeout=timeout_seconds)
    except queue.Empty as error:
        raise LocalModelUnavailable(
            f"The local model did not respond within {timeout_seconds:g} seconds."
        ) from error
    if succeeded:
        return value
    if isinstance(value, LocalModelUnavailable):
        raise value
    raise LocalModelUnavailable(f"The local model failed: {value}")
