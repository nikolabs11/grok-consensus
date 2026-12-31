"""Mocked HTTP transport tests for every provider adapter."""

from __future__ import annotations

import json
import os
import unittest
from typing import Any

from grok_consensus.providers import (
    AnthropicProvider,
    GeminiProvider,
    GrokProvider,
    HttpResponse,
    MockProvider,
    OpenAICompatProvider,
    ProviderError,
    extract_json_value,
    load_api_key,
)


class FakeTransport:
    def __init__(self, responses: list[HttpResponse] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def request(self, method, url, headers, body, timeout):
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers),
                "body": body,
                "timeout": timeout,
            }
        )
        if not self.responses:
            raise AssertionError("FakeTransport ran out of responses")
        return self.responses.pop(0)


def _json_response(payload: dict[str, Any], status: int = 200, headers: dict[str, str] | None = None) -> HttpResponse:
    return HttpResponse(status, headers or {}, json.dumps(payload).encode("utf-8"))


def _openai_payload(text: str, prompt_tokens: int = 11, completion_tokens: int = 7) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def _anthropic_payload(text: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 9, "output_tokens": 4},
    }


def _gemini_payload(text: str) -> dict[str, Any]:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 6},
    }


class EnvGuard:
    def __init__(self, **values: str | None) -> None:
        self.values = values
        self.prior: dict[str, str | None] = {}

    def __enter__(self) -> "EnvGuard":
        for key, value in self.values.items():
            self.prior[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return self

    def __exit__(self, *args: object) -> None:
        for key, value in self.prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class LoadApiKeyTests(unittest.TestCase):
    def test_missing_env_key_names_variable_without_leaking_values(self) -> None:
        sentinel = "super-secret-value-do-not-leak"
        with EnvGuard(XAI_API_KEY=None, GROK_API_KEY=None, OPENAI_API_KEY=sentinel):
            with self.assertRaises(ProviderError) as ctx:
                load_api_key(("XAI_API_KEY", "GROK_API_KEY"))
            message = str(ctx.exception)
            self.assertIn("XAI_API_KEY", message)
            self.assertNotIn(sentinel, message)
            self.assertNotIn("super-secret", message)

    def test_reads_first_nonempty_env_var(self) -> None:
        with EnvGuard(XAI_API_KEY="", GROK_API_KEY="  abc123  "):
            self.assertEqual(load_api_key(("XAI_API_KEY", "GROK_API_KEY")), "abc123")


class GrokProviderTests(unittest.TestCase):
    def test_auth_header_json_mode_and_token_accounting(self) -> None:
        transport = FakeTransport([_json_response(_openai_payload('{"ok": true, "n": 2}'))])
        sleeps: list[float] = []
        provider = GrokProvider(
            api_key="test-key-xai",
            transport=transport,
            sleeper=sleeps.append,
            cost_table={"grok-4": {"input_per_mtok": 3.0, "output_per_mtok": 15.0}},
        )
        result = provider.complete("return json", json_mode=True)
        self.assertEqual(result.parsed_json, {"ok": True, "n": 2})
        self.assertEqual(result.input_tokens, 11)
        self.assertEqual(result.output_tokens, 7)
        self.assertGreaterEqual(result.latency_ms, 0.0)
        self.assertIsNotNone(result.cost_usd)
        call = transport.calls[0]
        self.assertEqual(call["url"], "https://api.x.ai/v1/chat/completions")
        self.assertEqual(call["headers"]["authorization"], "Bearer test-key-xai")
        body = json.loads(call["body"].decode("utf-8"))
        self.assertEqual(body["model"], "grok-4")
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(sleeps, [])

    def test_vision_base64_payload(self) -> None:
        transport = FakeTransport([_json_response(_openai_payload('{"label":"ball"}'))])
        provider = GrokProvider(api_key="test-key-xai", transport=transport, sleeper=lambda _: None)
        provider.complete(
            "locate the ball",
            json_mode=True,
            images=[{"mime_type": "image/png", "data_b64": "abc123"}],
        )
        body = json.loads(transport.calls[0]["body"].decode("utf-8"))
        content = body["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "locate the ball"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,abc123")

    def test_retries_on_429_then_succeeds(self) -> None:
        transport = FakeTransport(
            [
                HttpResponse(429, {"retry-after": "0"}, b"rate limited"),
                _json_response(_openai_payload('{"ok": true}')),
            ]
        )
        sleeps: list[float] = []
        provider = GrokProvider(
            api_key="test-key-xai",
            transport=transport,
            sleeper=sleeps.append,
            retry_backoff=0.25,
        )
        result = provider.complete("ping", json_mode=True)
        self.assertEqual(result.parsed_json, {"ok": True})
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(sleeps, [0.0])

    def test_retries_on_5xx_and_fail_closed_after_budget(self) -> None:
        transport = FakeTransport(
            [
                HttpResponse(503, {}, b"nope"),
                HttpResponse(503, {}, b"nope"),
            ]
        )
        provider = GrokProvider(
            api_key="test-key-xai",
            transport=transport,
            sleeper=lambda _: None,
            max_retries=1,
        )
        with self.assertRaises(ProviderError) as ctx:
            provider.complete("ping", json_mode=True)
        self.assertIn("HTTP 503", str(ctx.exception))
        self.assertNotIn("test-key-xai", str(ctx.exception))

    def test_json_parse_error_fail_closed(self) -> None:
        transport = FakeTransport([_json_response(_openai_payload("not-json"))])
        provider = GrokProvider(api_key="test-key-xai", transport=transport, sleeper=lambda _: None)
        with self.assertRaises(ProviderError) as ctx:
            provider.complete("ping", json_mode=True)
        self.assertIn("JSON parse error", str(ctx.exception))

    def test_http_error_does_not_include_key(self) -> None:
        transport = FakeTransport([HttpResponse(401, {}, b'{"error":"unauthorized"}')])
        provider = GrokProvider(api_key="test-key-xai", transport=transport, sleeper=lambda _: None)
        with self.assertRaises(ProviderError) as ctx:
            provider.complete("ping")
        self.assertNotIn("test-key-xai", str(ctx.exception))

    def test_missing_env_key_error(self) -> None:
        with EnvGuard(XAI_API_KEY=None, GROK_API_KEY=None):
            with self.assertRaises(ProviderError) as ctx:
                GrokProvider(transport=FakeTransport())
            self.assertIn("XAI_API_KEY", str(ctx.exception))


class OpenAICompatProviderTests(unittest.TestCase):
    def test_default_endpoint_and_bearer_auth(self) -> None:
        transport = FakeTransport([_json_response(_openai_payload('{"a": 1}'))])
        provider = OpenAICompatProvider(
            api_key="test-key-openai",
            transport=transport,
            sleeper=lambda _: None,
        )
        result = provider.complete("hi", json_mode=True)
        self.assertEqual(result.parsed_json, {"a": 1})
        self.assertEqual(transport.calls[0]["url"], "https://api.openai.com/v1/chat/completions")
        self.assertEqual(transport.calls[0]["headers"]["authorization"], "Bearer test-key-openai")

    def test_custom_base_url(self) -> None:
        transport = FakeTransport([_json_response(_openai_payload('{"a": 1}'))])
        provider = OpenAICompatProvider(
            api_key="test-key-openai",
            base_url="https://llm.example.test/v1",
            model="custom-model",
            transport=transport,
            sleeper=lambda _: None,
        )
        provider.complete("hi", json_mode=True)
        self.assertEqual(transport.calls[0]["url"], "https://llm.example.test/v1/chat/completions")
        body = json.loads(transport.calls[0]["body"].decode("utf-8"))
        self.assertEqual(body["model"], "custom-model")


class AnthropicProviderTests(unittest.TestCase):
    def test_auth_headers_and_messages_url(self) -> None:
        transport = FakeTransport([_json_response(_anthropic_payload('{"ok": true}'))])
        provider = AnthropicProvider(
            api_key="test-key-anthropic",
            transport=transport,
            sleeper=lambda _: None,
        )
        result = provider.complete("hi", json_mode=True)
        self.assertEqual(result.parsed_json, {"ok": True})
        self.assertEqual(result.input_tokens, 9)
        call = transport.calls[0]
        self.assertEqual(call["url"], "https://api.anthropic.com/v1/messages")
        self.assertEqual(call["headers"]["x-api-key"], "test-key-anthropic")
        self.assertEqual(call["headers"]["anthropic-version"], "2023-06-01")

    def test_vision_base64_payload(self) -> None:
        transport = FakeTransport([_json_response(_anthropic_payload('{"ok": true}'))])
        provider = AnthropicProvider(
            api_key="test-key-anthropic",
            transport=transport,
            sleeper=lambda _: None,
        )
        provider.complete(
            "see",
            json_mode=True,
            images=[{"mime_type": "image/jpeg", "data_b64": "qqq"}],
        )
        body = json.loads(transport.calls[0]["body"].decode("utf-8"))
        content = body["messages"][0]["content"]
        self.assertEqual(content[1]["type"], "image")
        self.assertEqual(content[1]["source"]["type"], "base64")
        self.assertEqual(content[1]["source"]["media_type"], "image/jpeg")
        self.assertEqual(content[1]["source"]["data"], "qqq")

    def test_retry_429(self) -> None:
        transport = FakeTransport(
            [
                HttpResponse(429, {}, b"slow down"),
                _json_response(_anthropic_payload('{"ok": true}')),
            ]
        )
        provider = AnthropicProvider(
            api_key="test-key-anthropic",
            transport=transport,
            sleeper=lambda _: None,
        )
        result = provider.complete("hi", json_mode=True)
        self.assertEqual(result.parsed_json, {"ok": True})
        self.assertEqual(len(transport.calls), 2)

    def test_invalid_json_fail_closed(self) -> None:
        transport = FakeTransport([_json_response(_anthropic_payload("definitely not json"))])
        provider = AnthropicProvider(
            api_key="test-key-anthropic",
            transport=transport,
            sleeper=lambda _: None,
        )
        with self.assertRaises(ProviderError):
            provider.complete("hi", json_mode=True)

    def test_missing_env_key(self) -> None:
        with EnvGuard(ANTHROPIC_API_KEY=None):
            with self.assertRaises(ProviderError) as ctx:
                AnthropicProvider(transport=FakeTransport())
            self.assertIn("ANTHROPIC_API_KEY", str(ctx.exception))
            self.assertNotIn("test-key", str(ctx.exception))


class GeminiProviderTests(unittest.TestCase):
    def test_header_auth_not_query_string(self) -> None:
        transport = FakeTransport([_json_response(_gemini_payload('{"ok": true}'))])
        provider = GeminiProvider(
            api_key="test-key-gemini",
            transport=transport,
            sleeper=lambda _: None,
        )
        result = provider.complete("hi", json_mode=True)
        self.assertEqual(result.parsed_json, {"ok": True})
        self.assertEqual(result.output_tokens, 6)
        call = transport.calls[0]
        self.assertEqual(
            call["url"],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
        )
        self.assertNotIn("test-key-gemini", call["url"])
        self.assertEqual(call["headers"]["x-goog-api-key"], "test-key-gemini")
        body = json.loads(call["body"].decode("utf-8"))
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")

    def test_vision_inline_data(self) -> None:
        transport = FakeTransport([_json_response(_gemini_payload('{"ok": true}'))])
        provider = GeminiProvider(
            api_key="test-key-gemini",
            transport=transport,
            sleeper=lambda _: None,
        )
        provider.complete(
            "see",
            json_mode=True,
            images=[{"mime_type": "image/png", "data_b64": "zzz"}],
        )
        body = json.loads(transport.calls[0]["body"].decode("utf-8"))
        parts = body["contents"][0]["parts"]
        self.assertEqual(parts[1]["inline_data"]["mime_type"], "image/png")
        self.assertEqual(parts[1]["inline_data"]["data"], "zzz")

    def test_retry_500(self) -> None:
        transport = FakeTransport(
            [
                HttpResponse(500, {}, b"err"),
                _json_response(_gemini_payload('{"ok": true}')),
            ]
        )
        provider = GeminiProvider(
            api_key="test-key-gemini",
            transport=transport,
            sleeper=lambda _: None,
        )
        result = provider.complete("hi", json_mode=True)
        self.assertTrue(result.parsed_json["ok"])

    def test_invalid_provider_json_fail_closed(self) -> None:
        transport = FakeTransport([HttpResponse(200, {}, b"not-json")])
        provider = GeminiProvider(
            api_key="test-key-gemini",
            transport=transport,
            sleeper=lambda _: None,
        )
        with self.assertRaises(ProviderError) as ctx:
            provider.complete("hi", json_mode=True)
        self.assertIn("invalid JSON", str(ctx.exception))

    def test_missing_env_key(self) -> None:
        with EnvGuard(GEMINI_API_KEY=None, GOOGLE_API_KEY=None):
            with self.assertRaises(ProviderError) as ctx:
                GeminiProvider(transport=FakeTransport())
            self.assertIn("GEMINI_API_KEY", str(ctx.exception))


class MockProviderTests(unittest.TestCase):
    def test_deterministic_fixture(self) -> None:
        provider = MockProvider({"*": {"score": 1}}, model="mock-a", provider="mock")
        a = provider.complete("anything", json_mode=True)
        b = provider.complete("anything", json_mode=True)
        self.assertEqual(a.parsed_json, {"score": 1})
        self.assertEqual(a.text, b.text)
        self.assertEqual(len(provider.calls), 2)


class ExtractJsonTests(unittest.TestCase):
    def test_strips_markdown_fence(self) -> None:
        value = extract_json_value("```json\n{\"a\": 1}\n```")
        self.assertEqual(value, {"a": 1})

    def test_rejects_plain_text(self) -> None:
        with self.assertRaises(ProviderError):
            extract_json_value("hello")


if __name__ == "__main__":
    unittest.main()
