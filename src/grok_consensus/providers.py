"""Stdlib HTTP adapters for Grok, OpenAI-compatible, Anthropic, and Gemini APIs.

API keys are loaded from environment variables or an explicit constructor
argument. Keys are never logged, never included in exception messages, and
never written to disk by this module.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, MutableMapping, Protocol, Sequence

JSONDict = dict[str, Any]
SleepFn = Callable[[float], None]


class ProviderError(Exception):
    """Fail-closed provider or transport error. Messages never contain secrets."""


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


class HttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        ...


class UrllibTransport:
    """Default transport using ``urllib.request``."""

    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        req = urllib.request.Request(url, data=body, method=method)
        for key, value in headers.items():
            req.add_header(key, value)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_headers = {k.lower(): v for k, v in resp.headers.items()}
                return HttpResponse(int(resp.status), raw_headers, resp.read())
        except urllib.error.HTTPError as exc:
            raw_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            payload = exc.read() if exc.fp is not None else b""
            return HttpResponse(int(exc.code), raw_headers, payload)
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise ProviderError(f"network error: {type(reason).__name__}") from None
        except TimeoutError:
            raise ProviderError("network error: timeout") from None
        except ValueError:
            raise ProviderError("request error: invalid URL or header format") from None


@dataclass
class ImageInput:
    mime_type: str
    data_b64: str


@dataclass
class ProviderResult:
    provider: str
    model: str
    text: str
    parsed_json: Any | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    cost_usd: float | None
    raw: JSONDict = field(default_factory=dict)

    def to_dict(self) -> JSONDict:
        return {
            "provider": self.provider,
            "model": self.model,
            "text": self.text,
            "parsed_json": self.parsed_json,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
        }


def _validate_api_key(key: str, source_label: str) -> str:
    """Validate that an API key is non-empty and safe for HTTP headers without leaking it."""
    if not key:
        raise ProviderError(f"missing API key: set {source_label}")
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in key):
        raise ProviderError(
            f"invalid API key format in {source_label}: whitespace and control characters are not allowed"
        )
    return key


def load_api_key(env_vars: Sequence[str], explicit: str | None = None) -> str:
    """Return an API key from ``explicit`` or the first non-empty env var.

    Raises ``ProviderError`` naming the accepted environment variables.
    The error never includes environment values.
    """
    names = ", ".join(env_vars)
    if explicit is not None:
        return _validate_api_key(explicit.strip(), names)
    for name in env_vars:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return _validate_api_key(value.strip(), name)
    raise ProviderError(f"missing API key: set {names}")


def extract_json_value(text: str) -> Any:
    """Parse a JSON object or array from model text. Fail closed on errors."""
    if text is None:
        raise ProviderError("JSON parse error: empty model output")
    stripped = text.strip()
    if not stripped:
        raise ProviderError("JSON parse error: empty model output")
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start_obj = stripped.find("{")
        start_arr = stripped.find("[")
        starts = [i for i in (start_obj, start_arr) if i >= 0]
        if not starts:
            raise ProviderError("JSON parse error: model output is not valid JSON") from None
        start = min(starts)
        candidate = stripped[start:]
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            raise ProviderError("JSON parse error: model output is not valid JSON") from None
    if not isinstance(value, (dict, list)):
        raise ProviderError("JSON parse error: model output is not a JSON object or array")
    return value


def _normalize_images(images: Sequence[Any] | None) -> list[ImageInput]:
    if not images:
        return []
    out: list[ImageInput] = []
    for item in images:
        if isinstance(item, ImageInput):
            mime = item.mime_type
            data = item.data_b64
        elif isinstance(item, Mapping):
            mime = str(item.get("mime_type") or item.get("mime") or "image/png")
            data = item.get("data_b64") or item.get("b64") or item.get("data")
            if not data:
                raise ProviderError("image input missing base64 data")
            data = str(data)
        else:
            raise ProviderError("image input must be a mapping with mime_type and data_b64")
        if not mime.startswith("image/"):
            raise ProviderError("image mime_type must start with image/")
        out.append(ImageInput(mime_type=mime, data_b64=data))
    return out


def _estimate_cost(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    cost_table: Mapping[str, Mapping[str, float]] | None,
) -> float | None:
    if not cost_table or input_tokens is None or output_tokens is None:
        return None
    row = cost_table.get(model)
    if not row:
        return None
    in_rate = float(row.get("input_per_mtok", 0.0))
    out_rate = float(row.get("output_per_mtok", 0.0))
    return (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate


def _header_map(headers: Mapping[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {str(k).lower(): str(v) for k, v in headers.items()}


class BaseProvider:
    """Shared retry, timeout, and accounting logic."""

    provider_name = "base"
    env_vars: tuple[str, ...] = ()
    default_model = ""
    default_base_url = ""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 0.5,
        transport: HttpTransport | None = None,
        sleeper: SleepFn | None = None,
        cost_table: Mapping[str, Mapping[str, float]] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.model = model or self.default_model
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.transport: HttpTransport = transport or UrllibTransport()
        self.sleeper: SleepFn = sleeper or time.sleep
        self.cost_table = cost_table
        self.extra_headers = dict(extra_headers or {})
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self._api_key = load_api_key(self.env_vars, api_key)

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        images: Sequence[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        raise NotImplementedError

    def _post_json(self, url: str, headers: Mapping[str, str], payload: JSONDict) -> tuple[JSONDict, float]:
        body = json.dumps(payload).encode("utf-8")
        merged = {"content-type": "application/json", "accept": "application/json"}
        merged.update(self.extra_headers)
        merged.update(headers)
        attempt = 0
        started = time.perf_counter()
        while True:
            response = self.transport.request("POST", url, merged, body, self.timeout)
            status = int(response.status)
            if status == 429 or status >= 500:
                if attempt >= self.max_retries:
                    raise ProviderError(
                        f"{self.provider_name} HTTP {status} after {attempt + 1} attempt(s)"
                    )
                delay = self._retry_delay(response, attempt)
                self.sleeper(delay)
                attempt += 1
                continue
            if status >= 400:
                raise ProviderError(f"{self.provider_name} HTTP {status}")
            latency_ms = (time.perf_counter() - started) * 1000.0
            try:
                parsed = json.loads(response.body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ProviderError(f"{self.provider_name} returned invalid JSON") from None
            if not isinstance(parsed, dict):
                raise ProviderError(f"{self.provider_name} returned a non-object JSON payload")
            return parsed, latency_ms

    def _retry_delay(self, response: HttpResponse, attempt: int) -> float:
        headers = _header_map(response.headers)
        retry_after = headers.get("retry-after")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        return self.retry_backoff * (2 ** attempt)

    def _finalize(
        self,
        *,
        text: str,
        json_mode: bool,
        input_tokens: int | None,
        output_tokens: int | None,
        latency_ms: float,
        raw: JSONDict,
    ) -> ProviderResult:
        parsed: Any | None = None
        if json_mode:
            parsed = extract_json_value(text)
        elif text:
            try:
                maybe = json.loads(text)
                if isinstance(maybe, (dict, list)):
                    parsed = maybe
            except json.JSONDecodeError:
                parsed = None
        cost = _estimate_cost(self.model, input_tokens, output_tokens, self.cost_table)
        return ProviderResult(
            provider=self.provider_name,
            model=self.model,
            text=text,
            parsed_json=parsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            raw=raw,
        )


class OpenAICompatProvider(BaseProvider):
    """OpenAI Chat Completions API and compatible endpoints."""

    provider_name = "openai"
    env_vars = ("OPENAI_API_KEY",)
    default_model = "gpt-4.1"
    default_base_url = "https://api.openai.com/v1"

    def _auth_headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self._api_key}"}

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        images: Sequence[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        image_inputs = _normalize_images(images)
        user_content: Any
        if image_inputs:
            parts: list[JSONDict] = [{"type": "text", "text": prompt}]
            for image in image_inputs:
                url = f"data:{image.mime_type};base64,{image.data_b64}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            user_content = parts
        else:
            user_content = prompt
        messages: list[JSONDict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_content})
        payload: JSONDict = {"model": self.model, "messages": messages}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        url = f"{self.base_url}/chat/completions"
        raw, latency_ms = self._post_json(url, self._auth_headers(), payload)
        text = _openai_text(raw)
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        input_tokens = _optional_int(usage.get("prompt_tokens"))
        output_tokens = _optional_int(usage.get("completion_tokens"))
        return self._finalize(
            text=text,
            json_mode=json_mode,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw=raw,
        )


class GrokProvider(OpenAICompatProvider):
    """xAI Grok Chat Completions adapter (OpenAI-compatible)."""

    provider_name = "grok"
    env_vars = ("XAI_API_KEY", "GROK_API_KEY")
    default_model = "grok-4"
    default_base_url = "https://api.x.ai/v1"


class AnthropicProvider(BaseProvider):
    """Anthropic Messages API adapter."""

    provider_name = "anthropic"
    env_vars = ("ANTHROPIC_API_KEY",)
    default_model = "claude-sonnet-5-6"
    default_base_url = "https://api.anthropic.com"
    anthropic_version = "2023-06-01"

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        images: Sequence[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        image_inputs = _normalize_images(images)
        content: list[JSONDict] = [{"type": "text", "text": prompt}]
        for image in image_inputs:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": image.mime_type,
                        "data": image.data_b64,
                    },
                }
            )
        user_message: JSONDict = {"role": "user", "content": content if image_inputs else prompt}
        payload: JSONDict = {
            "model": self.model,
            "max_tokens": int(max_tokens or 1024),
            "messages": [user_message],
        }
        sys_text = system or ""
        if json_mode:
            json_instruction = "Respond with a single JSON object and no surrounding prose."
            sys_text = f"{sys_text}\n{json_instruction}".strip() if sys_text else json_instruction
        if sys_text:
            payload["system"] = sys_text
        if temperature is not None:
            payload["temperature"] = temperature
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": self.anthropic_version,
        }
        url = f"{self.base_url}/v1/messages"
        raw, latency_ms = self._post_json(url, headers, payload)
        text = _anthropic_text(raw)
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        input_tokens = _optional_int(usage.get("input_tokens"))
        output_tokens = _optional_int(usage.get("output_tokens"))
        return self._finalize(
            text=text,
            json_mode=json_mode,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw=raw,
        )


class GeminiProvider(BaseProvider):
    """Google Gemini generateContent adapter."""

    provider_name = "gemini"
    env_vars = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    default_model = "gemini-2.5-pro"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        images: Sequence[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        image_inputs = _normalize_images(images)
        parts: list[JSONDict] = [{"text": prompt}]
        for image in image_inputs:
            parts.append({"inline_data": {"mime_type": image.mime_type, "data": image.data_b64}})
        payload: JSONDict = {"contents": [{"role": "user", "parts": parts}]}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        generation: JSONDict = {}
        if json_mode:
            generation["responseMimeType"] = "application/json"
        if temperature is not None:
            generation["temperature"] = temperature
        if max_tokens is not None:
            generation["maxOutputTokens"] = max_tokens
        if generation:
            payload["generationConfig"] = generation
        headers = {"x-goog-api-key": self._api_key}
        url = f"{self.base_url}/models/{self.model}:generateContent"
        raw, latency_ms = self._post_json(url, headers, payload)
        text = _gemini_text(raw)
        usage = raw.get("usageMetadata") if isinstance(raw.get("usageMetadata"), dict) else {}
        input_tokens = _optional_int(usage.get("promptTokenCount"))
        output_tokens = _optional_int(usage.get("candidatesTokenCount"))
        return self._finalize(
            text=text,
            json_mode=json_mode,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw=raw,
        )


class MockProvider:
    """Deterministic fixture provider for offline tests and ``grok-consensus demo``."""

    provider_name = "mock"

    def __init__(
        self,
        fixtures: Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        model: str = "mock",
        provider: str = "mock",
        json_mode_default: bool = True,
    ) -> None:
        self.model = model
        self.provider_name = provider
        self.json_mode_default = json_mode_default
        self._sequence: list[Any] = []
        self._by_prompt: dict[str, Any] = {}
        self._cursor = 0
        if fixtures is None:
            self._by_prompt = {}
        elif isinstance(fixtures, Mapping):
            self._by_prompt = {str(k): v for k, v in fixtures.items()}
        else:
            self._sequence = list(fixtures)
        self.calls: list[JSONDict] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        images: Sequence[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "json_mode": json_mode,
                "images": list(images or []),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        fixture = self._next_fixture(prompt)
        if isinstance(fixture, ProviderResult):
            return fixture
        if isinstance(fixture, Mapping) and "text" in fixture:
            text = str(fixture.get("text") or "")
            parsed = fixture.get("parsed_json")
            input_tokens = _optional_int(fixture.get("input_tokens"))
            output_tokens = _optional_int(fixture.get("output_tokens"))
            latency_ms = float(fixture.get("latency_ms") or 1.0)
        elif isinstance(fixture, (dict, list)):
            parsed = fixture
            text = json.dumps(fixture, sort_keys=True, separators=(",", ":"))
            input_tokens = 8
            output_tokens = 16
            latency_ms = 1.0
        else:
            text = "" if fixture is None else str(fixture)
            parsed = None
            input_tokens = 8
            output_tokens = 16
            latency_ms = 1.0
        want_json = json_mode or self.json_mode_default
        if want_json and parsed is None:
            parsed = extract_json_value(text)
        if want_json and parsed is not None and not text:
            text = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        return ProviderResult(
            provider=self.provider_name,
            model=self.model,
            text=text,
            parsed_json=parsed if want_json or isinstance(parsed, (dict, list)) else parsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=0.0,
            raw={"fixture": True},
        )

    def _next_fixture(self, prompt: str) -> Any:
        if prompt in self._by_prompt:
            return self._by_prompt[prompt]
        if "*" in self._by_prompt:
            return self._by_prompt["*"]
        if self._sequence:
            item = self._sequence[self._cursor % len(self._sequence)]
            self._cursor += 1
            return item
        raise ProviderError("mock provider has no fixture for this prompt")


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _openai_text(raw: Mapping[str, Any]) -> str:
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError("openai-compatible response missing choices")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ProviderError("openai-compatible response missing choices")
    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ProviderError("openai-compatible response missing message")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, Mapping) and part.get("type") in (None, "text"):
                texts.append(str(part.get("text") or ""))
        return "".join(texts)
    raise ProviderError("openai-compatible response missing text content")


def _anthropic_text(raw: Mapping[str, Any]) -> str:
    content = raw.get("content")
    if not isinstance(content, list) or not content:
        raise ProviderError("anthropic response missing content")
    texts = []
    for part in content:
        if isinstance(part, Mapping) and part.get("type") == "text":
            texts.append(str(part.get("text") or ""))
    if not texts:
        raise ProviderError("anthropic response missing text content")
    return "".join(texts)


def _gemini_text(raw: Mapping[str, Any]) -> str:
    candidates = raw.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ProviderError("gemini response missing candidates")
    first = candidates[0]
    if not isinstance(first, Mapping):
        raise ProviderError("gemini response missing candidates")
    content = first.get("content")
    if not isinstance(content, Mapping):
        raise ProviderError("gemini response missing content")
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ProviderError("gemini response missing parts")
    texts = []
    for part in parts:
        if isinstance(part, Mapping) and "text" in part:
            texts.append(str(part.get("text") or ""))
    if not texts:
        raise ProviderError("gemini response missing text content")
    return "".join(texts)


PROVIDER_FACTORIES: dict[str, type] = {
    "grok": GrokProvider,
    "xai": GrokProvider,
    "openai": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
    "mock": MockProvider,
}


def build_provider(
    spec: str,
    *,
    transport: HttpTransport | None = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    api_key: str | None = None,
    fixtures: Mapping[str, Any] | Sequence[Any] | None = None,
) -> Any:
    """Build a provider from ``name`` or ``name:model``."""
    raw = spec.strip()
    if not raw:
        raise ProviderError("empty provider spec")
    if ":" in raw:
        name, model = raw.split(":", 1)
    else:
        name, model = raw, ""
    name = name.strip().lower()
    model = model.strip()
    if name == "mock":
        return MockProvider(fixtures or {"*": {"ok": True}}, model=model or "mock")
    factory = PROVIDER_FACTORIES.get(name)
    if factory is None or factory is MockProvider:
        raise ProviderError(f"unknown provider: {name}")
    kwargs: MutableMapping[str, Any] = {
        "timeout": timeout,
        "max_retries": max_retries,
        "transport": transport,
        "api_key": api_key,
    }
    if model:
        kwargs["model"] = model
    return factory(**kwargs)
