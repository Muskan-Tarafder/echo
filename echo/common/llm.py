import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import requests
from pydantic import BaseModel

Transport = Callable[[str, dict, dict, float], tuple[int, dict]]


class ProviderConfig(BaseModel):
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None


class LLMConfig(BaseModel):
    providers: list[ProviderConfig]
    fallback_order: list[str]
    cache_dir: str = ".cache/llm"
    max_retries: int = 3
    backoff_s: float = 1.0
    timeout_s: float = 60.0


class LLMError(RuntimeError):
    pass


def http_transport(
    url: str, headers: dict, payload: dict, timeout: float
) -> tuple[int, dict]:
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    try:
        body = response.json()
    except ValueError:
        body = {}
    return response.status_code, body


class LLMClient:
    def __init__(
        self,
        config: LLMConfig,
        transport: Transport = http_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.transport = transport
        self.sleep = sleep
        self.cache_dir = Path(config.cache_dir)
        self.providers = {p.name: p for p in config.providers}

    def chat(self, messages: list[dict], **params) -> str:
        key = self._cache_key(messages, params)
        cached = self._read_cache(key)
        if cached is not None:
            return cached
        text = self._call_with_fallback(messages, params)
        self._write_cache(key, text)
        return text

    def _call_with_fallback(self, messages: list[dict], params: dict) -> str:
        errors = []
        for name in self.config.fallback_order:
            provider = self.providers[name]
            try:
                return self._call_provider(provider, messages, params)
            except LLMError as error:
                errors.append(f"{name}: {error}")
        raise LLMError("all providers failed: " + "; ".join(errors))

    def _call_provider(
        self, provider: ProviderConfig, messages: list[dict], params: dict
    ) -> str:
        url = provider.base_url.rstrip("/") + "/chat/completions"
        payload = {"model": provider.model, "messages": messages, **params}
        headers = self._headers(provider)
        for attempt in range(self.config.max_retries + 1):
            try:
                status, body = self.transport(
                    url, headers, payload, self.config.timeout_s
                )
            except (requests.RequestException, OSError) as error:
                raise LLMError(f"unreachable: {error}") from error
            if status == 200:
                return body["choices"][0]["message"]["content"]
            if status != 429:
                raise LLMError(f"status {status}")
            if attempt < self.config.max_retries:
                self.sleep(self.config.backoff_s * 2**attempt)
        raise LLMError("rate limited")

    def _headers(self, provider: ProviderConfig) -> dict:
        headers = {"Content-Type": "application/json"}
        if provider.api_key_env:
            headers["Authorization"] = (
                f"Bearer {os.environ.get(provider.api_key_env, '')}"
            )
        return headers

    def _cache_key(self, messages: list[dict], params: dict) -> str:
        blob = json.dumps({"m": messages, "p": params}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> str | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["text"]

    def _write_cache(self, key: str, text: str) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps({"text": text}), encoding="utf-8")
