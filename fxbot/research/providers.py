"""Provider-neutral JSON chat completion clients for research extraction.

No SDK is required. A locally hosted Ollama-compatible endpoint or another
OpenAI-compatible endpoint can be configured through environment variables.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit


class LLMProvider(Protocol):
    provider_name: str
    model: str

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return one JSON object from the configured model."""


@dataclass(frozen=True)
class OpenAICompatibleProvider:
    base_url: str
    model: str
    api_key: str | None = None
    timeout: float = 120.0
    provider_name: str = "openai_compatible"

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(self.timeout, (int, float)) or self.timeout <= 0:
            raise ValueError("timeout must be positive")
        parts = urlsplit(self.base_url.strip())
        if parts.scheme not in {"https", "http"} or not parts.hostname:
            raise ValueError("base_url must be an HTTP(S) URL")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("base_url must not contain credentials, query or fragment")
        if parts.scheme == "http" and parts.hostname not in {
            "localhost", "127.0.0.1", "::1"
        }:
            raise ValueError("non-local LLM endpoints must use HTTPS")
        if not parts.path.rstrip("/"):
            raise ValueError("base_url must include the API prefix, e.g. /v1")

    @property
    def endpoint(self) -> str:
        base = self.base_url.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(8 * 1024 * 1024 + 1)
        except urllib.error.HTTPError as exc:
            # Do not include request headers or credentials in the error.
            detail = exc.read(2048).decode("utf-8", errors="replace")
            raise RuntimeError(
                f"LLM endpoint returned HTTP {exc.code}: {detail[:1000]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"LLM endpoint request failed: {exc}") from exc

        if len(raw) > 8 * 1024 * 1024:
            raise RuntimeError("LLM response exceeded the 8 MiB safety limit")
        try:
            envelope = json.loads(raw.decode("utf-8"))
            content = envelope["choices"][0]["message"]["content"]
            result = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM endpoint did not return a valid JSON chat completion") from exc
        if not isinstance(result, dict):
            raise RuntimeError("LLM response content must be one JSON object")
        return result


def provider_from_env(
    *,
    base_url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
) -> OpenAICompatibleProvider:
    """Build the provider from explicit values or KFX_LLM_* environment settings.

    KFX_LLM_API_KEY is optional for local endpoints. Never commit it to the repo.
    """
    resolved_url = base_url or os.getenv("KFX_LLM_BASE_URL")
    resolved_model = model or os.getenv("KFX_LLM_MODEL")
    resolved_timeout = timeout if timeout is not None else float(
        os.getenv("KFX_LLM_TIMEOUT", "120")
    )
    if not resolved_url:
        raise ValueError(
            "LLM is not configured: set KFX_LLM_BASE_URL "
            "(for example, http://localhost:11434/v1)"
        )
    if not resolved_model:
        raise ValueError("LLM is not configured: set KFX_LLM_MODEL")
    return OpenAICompatibleProvider(
        base_url=resolved_url,
        model=resolved_model,
        api_key=os.getenv("KFX_LLM_API_KEY") or None,
        timeout=resolved_timeout,
    )
