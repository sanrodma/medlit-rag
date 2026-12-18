import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from medlitrag.generation.prompt import build_prompt
from medlitrag.generation.validator import extractive_answer
from medlitrag.models import Passage

LLM_REQUEST_TIMEOUT_SECONDS = 180
LLM_MAX_OUTPUT_TOKENS = 4096


def normalize_base_url(base_url: str) -> str:
    value = base_url.strip().rstrip("/")
    if not value:
        raise ValueError("Enter an OpenAI-compatible API base URL")

    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("API base URL must be an absolute HTTP or HTTPS URL")
    if parsed.query or parsed.fragment:
        raise ValueError("API base URL must not include a query or fragment")

    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


class LocalExtractiveBackend:
    name = "local-extractive"

    def generate(self, query: str, passages: list[tuple[Passage, float]]) -> str:
        return extractive_answer(query, passages)


class OpenAICompatibleBackend:
    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str = "", model: str = ""):
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key
        self.model = model

    def discover_models(self) -> list[str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(f"{self.base_url}/models", headers=headers, method="GET")
        try:
            with urlopen(request, timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Model discovery failed: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise RuntimeError("Model discovery returned an invalid OpenAI-compatible response")
        return [
            item["id"]
            for item in payload["data"]
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
        ]

    def generate(self, query: str, passages: list[tuple[Passage, float]]) -> str:
        if not self.model:
            raise ValueError("Select or enter a model")

        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a citation-grounded RAG technology demonstration. Use only supplied passages and cite claims with [n].",
                    },
                    {"role": "user", "content": build_prompt(query, passages)},
                ],
                "temperature": 0,
                "seed": 42,
                "max_tokens": LLM_MAX_OUTPUT_TOKENS,
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=LLM_REQUEST_TIMEOUT_SECONDS) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("LLM returned an invalid OpenAI-compatible response")
        choices = payload.get("choices", [])
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("LLM returned no choices")
        choice = choices[0]
        message = choice.get("message", {})
        if not isinstance(message, dict):
            raise RuntimeError("LLM returned an invalid message")
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                item["text"]
                for item in content
                if isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            )
        if not isinstance(content, str) or not content.strip():
            refusal = message.get("refusal")
            if isinstance(refusal, str) and refusal.strip():
                return refusal.strip()
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                raise RuntimeError(
                    "LLM exhausted the output-token limit without returning user-visible content"
                )
            raise RuntimeError("LLM returned empty content")
        return content.strip()
