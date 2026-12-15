"""
Model access for LegalMesh. Each request uses the provider, key and model the visitor chose.

Anthropic goes through the Anthropic SDK. Every other provider is reached through its
OpenAI-compatible chat completions endpoint. The list of providers is fixed, so the
server only ever sends a visitor's key to the provider it belongs to.
"""

import os
import re
from dataclasses import dataclass
from typing import Optional

import anthropic
import httpx

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
TIMEOUT = 120.0
THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    base_url: str = ""  # OpenAI-compatible base URL. Empty for Anthropic, which uses its SDK.
    default_model: str = ""
    key_prefix: str = ""  # Lets the page pick the provider when a key is pasted.
    key_url: str = ""
    token_param: str = "max_tokens"


PROVIDERS = {p.id: p for p in (
    Provider("anthropic", "Anthropic", default_model=MODEL, key_prefix="sk-ant-", key_url="https://console.anthropic.com/settings/keys"),
    Provider("nvidia", "NVIDIA", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3-ultra-550b-a55b", "nvapi-", "https://build.nvidia.com/settings/api-keys"),
    Provider("openai", "OpenAI", "https://api.openai.com/v1", key_url="https://platform.openai.com/api-keys", token_param="max_completion_tokens"),
    Provider("google", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", key_prefix="AIza", key_url="https://aistudio.google.com/apikey"),
    Provider("groq", "Groq", "https://api.groq.com/openai/v1", key_prefix="gsk_", key_url="https://console.groq.com/keys"),
    Provider("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", key_prefix="sk-or-", key_url="https://openrouter.ai/keys"),
    Provider("mistral", "Mistral", "https://api.mistral.ai/v1", key_url="https://console.mistral.ai/api-keys"),
    Provider("together", "Together AI", "https://api.together.xyz/v1", key_url="https://api.together.ai/settings/api-keys"),
    Provider("deepseek", "DeepSeek", "https://api.deepseek.com/v1", key_url="https://platform.deepseek.com/api_keys"),
    Provider("xai", "xAI", "https://api.x.ai/v1", key_prefix="xai-", key_url="https://console.x.ai"),
    Provider("fireworks", "Fireworks AI", "https://api.fireworks.ai/inference/v1", key_prefix="fw_", key_url="https://fireworks.ai/account/api-keys"),
    Provider("cerebras", "Cerebras", "https://api.cerebras.ai/v1", key_prefix="csk-", key_url="https://cloud.cerebras.ai"),
)}


class RefusedError(Exception):
    """The model declined the request."""


class ProviderError(Exception):
    """A provider other than Anthropic returned an error. Carries only the status, never request details."""

    def __init__(self, provider: Provider, status: int):
        super().__init__(f"{provider.id} returned {status}")
        self.provider = provider
        self.status = status


@dataclass(frozen=True)
class Keys:
    """Keys for one request. Never logged or stored."""

    api_key: str = ""  # The model provider's key.
    courtlistener: Optional[str] = None
    trustfoundry: Optional[str] = None
    provider: str = "anthropic"
    model: str = ""

    def __repr__(self) -> str:
        return "Keys(<hidden>)"


class Client:
    """One visitor's connection to one provider and model."""

    def __init__(self, provider: Provider, api_key: str, model: str = ""):
        self.provider = provider
        self.model = model or provider.default_model
        self._api_key = api_key
        self._anthropic = anthropic.AsyncAnthropic(api_key=api_key, timeout=TIMEOUT, max_retries=1) if not provider.base_url else None

    def __repr__(self) -> str:
        return f"Client({self.provider.id}, <hidden>)"

    async def ask(self, prompt: str, effort: str, max_tokens: int) -> str:
        if self._anthropic:
            return await self._ask_anthropic(prompt, effort, max_tokens)
        return await self._ask_compatible(prompt, max_tokens)

    async def _ask_anthropic(self, prompt: str, effort: str, max_tokens: int) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            response = await self._anthropic.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": effort},
                messages=messages,
            )
        except anthropic.BadRequestError:
            if self.model == MODEL:
                raise
            # Older Claude models reject the fallback and effort settings. Ask again without them.
            response = await self._anthropic.messages.create(model=self.model, max_tokens=min(max_tokens, 8192), messages=messages)
        if response.stop_reason == "refusal":
            raise RefusedError()
        return "".join(block.text for block in response.content if block.type == "text")

    async def _ask_compatible(self, prompt: str, max_tokens: int) -> str:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        limited = {**body, self.provider.token_param: min(max_tokens, 8192)}
        async with httpx.AsyncClient(timeout=TIMEOUT) as http:
            resp = await self._post(http, limited)
            if resp.status_code == 400:
                # Some models allow fewer output tokens than this. Let the provider apply its own limit.
                resp = await self._post(http, body)
        if resp.status_code != 200:
            raise ProviderError(self.provider, resp.status_code)
        try:
            choice = resp.json()["choices"][0]
            text = choice["message"].get("content") or ""
        except (ValueError, LookupError, TypeError, AttributeError):
            raise ProviderError(self.provider, 502) from None
        if choice.get("finish_reason") == "content_filter" and not text:
            raise RefusedError()
        # Reasoning models can put their thinking inline. Only the answer is used.
        return THINK.sub("", str(text)).strip()

    async def _post(self, http: httpx.AsyncClient, body: dict) -> httpx.Response:
        try:
            return await http.post(f"{self.provider.base_url}/chat/completions", json=body, headers={"Authorization": f"Bearer {self._api_key}"})
        except httpx.HTTPError:
            raise ProviderError(self.provider, 502) from None

    async def list_models(self) -> list:
        """Model IDs this key can use, for the page's model picker."""
        if self._anthropic:
            page = await self._anthropic.models.list(limit=100)
            return [model.id for model in page.data]
        try:
            async with httpx.AsyncClient(timeout=20.0) as http:
                resp = await http.get(f"{self.provider.base_url}/models", headers={"Authorization": f"Bearer {self._api_key}"})
        except httpx.HTTPError:
            raise ProviderError(self.provider, 502) from None
        if resp.status_code != 200:
            raise ProviderError(self.provider, resp.status_code)
        try:
            rows = resp.json().get("data") or []
            ids = sorted({str(row["id"]).removeprefix("models/") for row in rows if isinstance(row, dict) and row.get("id")})
        except (ValueError, AttributeError, TypeError):
            raise ProviderError(self.provider, 502) from None
        return ids[:1000]


def make_client(keys: Keys) -> Client:
    return Client(PROVIDERS[keys.provider], keys.api_key, keys.model)


async def ask(client: Client, prompt: str, effort: str, max_tokens: int) -> str:
    return await client.ask(prompt, effort, max_tokens)
