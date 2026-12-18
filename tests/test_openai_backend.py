import json
from unittest.mock import patch

import pytest

from medlitrag.generation.backends import (
    LLM_MAX_OUTPUT_TOKENS,
    LLM_REQUEST_TIMEOUT_SECONDS,
    OpenAICompatibleBackend,
)


def test_openai_compatible_backend_normalizes_base_url():
    backend = OpenAICompatibleBackend("http://127.0.0.1:1234/")
    assert backend.base_url == "http://127.0.0.1:1234/v1"


def test_openai_compatible_backend_does_not_duplicate_v1():
    backend = OpenAICompatibleBackend("http://127.0.0.1:1234/v1/")
    assert backend.base_url == "http://127.0.0.1:1234/v1"


def test_openai_compatible_backend_rejects_non_http_url():
    try:
        OpenAICompatibleBackend("file:///tmp/endpoint")
    except ValueError as exc:
        assert "HTTP or HTTPS" in str(exc)
    else:
        raise AssertionError("Expected URL validation")


def test_model_discovery_uses_openai_models_endpoint():
    backend = OpenAICompatibleBackend("http://127.0.0.1:1234", api_key="test-key")
    response = patch(
        "medlitrag.generation.backends.urlopen",
        return_value=MockResponse(
            json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]}).encode()
        ),
    )
    with response as mocked_urlopen:
        assert backend.discover_models() == ["model-a", "model-b"]
        request = mocked_urlopen.call_args.args[0]
        assert request.full_url == "http://127.0.0.1:1234/v1/models"
        assert request.get_header("Authorization") == "Bearer test-key"


def test_openai_compatible_backend_requires_model():
    backend = OpenAICompatibleBackend("http://127.0.0.1:1234")
    try:
        backend.generate("What is asthma?", [])
    except ValueError as exc:
        assert "Select or enter" in str(exc)
    else:
        raise AssertionError("Expected model validation")


def test_generate_accepts_text_parts_and_uses_long_local_runtime_budget():
    backend = OpenAICompatibleBackend("http://127.0.0.1:1234", model="local-model")
    response = MockResponse(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": [{"type": "text", "text": "A concise answer."}]},
                        "finish_reason": "stop",
                    }
                ]
            }
        ).encode()
    )
    with patch("medlitrag.generation.backends.urlopen", return_value=response) as mocked_urlopen:
        assert backend.generate("What is hypertension?", []) == "A concise answer."
    (request,) = mocked_urlopen.call_args.args
    body = json.loads(request.data)
    assert body["max_tokens"] == LLM_MAX_OUTPUT_TOKENS
    assert mocked_urlopen.call_args.kwargs["timeout"] == LLM_REQUEST_TIMEOUT_SECONDS
    assert body["max_tokens"] >= 4096
    assert mocked_urlopen.call_args.kwargs["timeout"] >= 180


def test_empty_reasoning_only_completion_reports_token_limit_without_exposing_reasoning():
    backend = OpenAICompatibleBackend("http://127.0.0.1:1234", model="local-model")
    response = MockResponse(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "private reasoning"},
                        "finish_reason": "length",
                    }
                ]
            }
        ).encode()
    )
    with patch("medlitrag.generation.backends.urlopen", return_value=response):
        with pytest.raises(RuntimeError, match="output-token limit") as exc:
            backend.generate("What is hypertension?", [])
    assert "private reasoning" not in str(exc.value)


class MockResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.content
