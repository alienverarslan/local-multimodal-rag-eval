"""Unified LLM client — supports all providers via LiteLLM.

Supported providers:
    openai    -> openai/gpt-4o-mini, openai/gpt-4o, ...
    anthropic -> anthropic/claude-3-5-haiku-20241022, ...
    google    -> gemini/gemini-2.0-flash, ...
    cohere    -> command-r-plus, ...
    ollama    -> ollama/qwen3:8b, ollama/llama3.2, ...

Usage:
    client = LLMClient(provider="ollama", model="qwen3:8b")
    answer = client.complete([{"role": "user", "content": "Hello!"}])
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

# <think>...</think> blocks (for thinking modes such as qwen3)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Contents of ```json ... ``` or ``` ... ``` blocks
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Unified LLM interface built on LiteLLM."""

    PROVIDER_PREFIX = {
        "openai": "",
        "anthropic": "anthropic/",
        "google": "gemini/",
        "cohere": "command-",
        "ollama": "ollama/",
    }

    def __init__(
        self,
        provider: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.api_base = api_base
        self.extra_kwargs = kwargs

        try:
            import litellm
            self._litellm = litellm
        except ImportError:
            raise ImportError("litellm not installed: pip install litellm")

        # Quiet mode
        self._litellm.set_verbose = False

        self._model_str = self._build_model_string()
        logger.info(f"LLMClient ready: {self._model_str}")

    def _build_model_string(self) -> str:
        """Builds the model string LiteLLM expects."""
        if self.provider == "openai":
            return self.model
        if self.provider == "anthropic":
            return f"anthropic/{self.model}"
        if self.provider == "google":
            return f"gemini/{self.model}"
        if self.provider == "cohere":
            # Cohere models are used directly
            return self.model
        if self.provider == "ollama":
            return f"ollama/{self.model}"
        # Custom provider: use the model string as-is
        return self.model

    def complete(self, messages: List[Dict[str, str]], **override: Any) -> str:
        """Sends a message list to the LLM and returns the assistant reply."""
        kwargs: Dict[str, Any] = {
            "model": self._model_str,
            "messages": messages,
            "temperature": override.get("temperature", self.temperature),
            "max_tokens": override.get("max_tokens", self.max_tokens),
        }

        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.provider == "ollama" and not self.api_base:
            kwargs["api_base"] = "http://localhost:11434"

        kwargs.update(self.extra_kwargs)

        for attempt in range(3):
            try:
                response = self._litellm.completion(**kwargs)
                return response.choices[0].message.content or ""
            except Exception as e:
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning(f"LLM error ({attempt+1}/3): {e}. waiting {wait}s...")
                    time.sleep(wait)
                else:
                    logger.error(f"LLM call failed: {e}")
                    raise

    def complete_with_json(
        self,
        messages: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Call expecting JSON output. Returns an empty dict on failed parse."""
        # Add a system message for JSON mode
        json_messages = list(messages)
        sys_note = (
            "Respond with ONLY valid JSON. "
            "Do NOT write any explanation, markdown code block, or extra text."
        )
        if json_messages and json_messages[0]["role"] == "system":
            json_messages[0] = {
                "role": "system",
                "content": json_messages[0]["content"] + "\n\n" + sys_note,
            }
        else:
            json_messages.insert(0, {"role": "system", "content": sys_note})

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                # On retry, raise the temperature a bit; otherwise a
                # deterministic model reproduces the same broken response.
                override: Dict[str, Any] = {}
                if attempt > 0:
                    override["temperature"] = max(self.temperature, 0.2 * attempt)

                raw = self.complete(json_messages, **override)

                if not raw or not raw.strip():
                    raise ValueError("Model returned a completely empty response.")

                return _parse_json_loose(raw)
            except (json.JSONDecodeError, ValueError) as e:
                last_err = e
                if attempt < 2:
                    logger.warning(
                        f"JSON parse error ({attempt+1}/3): {e}. Retrying..."
                    )
                else:
                    logger.error(
                        f"JSON parse failed: {e}. Returning empty dict."
                    )
                    return {}
        return {}

    def stream(self, messages: List[Dict[str, str]]):
        """Token stream. Returns a generator."""
        kwargs: Dict[str, Any] = {
            "model": self._model_str,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.provider == "ollama" and not self.api_base:
            kwargs["api_base"] = "http://localhost:11434"

        for chunk in self._litellm.completion(**kwargs):
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


def _parse_json_loose(raw: str) -> Dict[str, Any]:
    """Extracts a JSON object from raw LLM output.

    Tries the following steps, returning on the first success:
      1. Strip <think>...</think> blocks
      2. Prefer the contents of ```json ... ``` code blocks
      3. Try parsing as-is
      4. Try parsing the slice between the first '{' and the last '}'
      5. Repair common defects (trailing comma, single quotes) and retry
    Raises ValueError on failure; the upper level triggers a retry.
    """
    text = _THINK_RE.sub("", raw).strip()
    if not text:
        raise ValueError("Response was empty outside the <think> block.")

    # Extract the contents of ```json ... ``` or ``` ... ``` blocks
    fence = _FENCE_RE.search(text)
    if fence:
        inner = fence.group(1).strip()
        if inner:
            try:
                return json.loads(inner)
            except json.JSONDecodeError:
                text = inner  # try slicing anyway

    # Plain parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # { ... } slice
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object (`{...}`) found in the response.")
    candidate = text[start : end + 1]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Repair common defects
    repaired = candidate
    # Remove trailing commas: {"a":1,} or [1,2,]
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    # Convert single quotes to double quotes (crude but effective for keys/values)
    if '"' not in repaired and "'" in repaired:
        repaired = repaired.replace("'", '"')
    return json.loads(repaired)


def build_llm_client(config: Dict[str, Any]) -> LLMClient:
    """Builds an LLMClient from a configuration dict."""
    return LLMClient(
        provider=config.get("provider", "ollama"),
        model=config.get("model", "qwen3:8b"),
        temperature=config.get("temperature", 0.0),
        max_tokens=config.get("max_tokens", 1024),
        api_key=config.get("api_key") or os.environ.get(
            {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "google": "GOOGLE_API_KEY",
                "cohere": "COHERE_API_KEY",
            }.get(config.get("provider", ""), ""),
            None,
        ),
        api_base=config.get("api_base"),
    )
