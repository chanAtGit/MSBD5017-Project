from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from crypto_quant.agent_api import summarise


SYSTEM_PROMPT = """You are the interpretation layer of a crypto quantitative research agent.
You must only interpret the supplied deterministic quantitative record. Never invent prices,
metrics, p-values, returns, or on-chain facts. Treat signal=0 as flat/no-trade. Explicitly state
model caveats when validity is not fully valid. This is research output, not financial advice.
Never claim on-chain data improves decisions unless incremental_value.decision_use_approved is true.
Return one JSON object with keys: headline, thesis, evidence, caveats, action, confidence_note.
'evidence' and 'caveats' must be arrays of short strings. Keep the output concise and technical.
"""


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        value = json.loads(match.group(0))
        if isinstance(value, dict):
            return value
    raise ValueError("LLM response was not a JSON object")


@dataclass
class _OpenAICompatibleInterpreter:
    """Shared interpretation adapter for OpenAI-compatible chat APIs."""

    api_key: str
    model: str
    base_url: str
    provider_name: str
    timeout: int = 60
    extra_headers: Optional[Dict[str, str]] = None
    force_json_output: bool = False
    disable_thinking: bool = False

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        digest = summarise(record)
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Interpret this deterministic research digest:\n" + json.dumps(digest, ensure_ascii=False),
                },
            ],
        }
        if self.force_json_output:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.extra_headers:
            headers.update(self.extra_headers)

        request = Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"{self.provider_name} HTTP {exc.code}: {detail}") from None
        except URLError as exc:
            raise RuntimeError(f"{self.provider_name} network error: {exc.reason}") from None

        try:
            text = body["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Unexpected {self.provider_name} response: {body}") from exc
        result = _extract_json(text)
        result["mode"] = f"{self.provider_name.lower()}_llm"
        result["model"] = self.model
        return result


@dataclass
class OpenRouterInterpreter(_OpenAICompatibleInterpreter):
    base_url: str = "https://openrouter.ai/api/v1"
    provider_name: str = "OpenRouter"
    timeout: int = 60
    extra_headers: Optional[Dict[str, str]] = None
    force_json_output: bool = False
    disable_thinking: bool = False

    def __post_init__(self) -> None:
        if self.extra_headers is None:
            self.extra_headers = {
                "HTTP-Referer": "https://github.com/chanAtGit/MSBD5017-Project",
                "X-Title": "HKUST MSBD5017 Crypto Research Agent",
            }

    @classmethod
    def from_env(cls) -> "OpenRouterInterpreter":
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        model = os.getenv("OPENROUTER_MODEL", "").strip()
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is missing")
        if not model:
            raise RuntimeError("OPENROUTER_MODEL is missing")
        return cls(api_key=key, model=model)


@dataclass
class DeepSeekInterpreter(_OpenAICompatibleInterpreter):
    base_url: str = "https://api.deepseek.com"
    provider_name: str = "DeepSeek"
    timeout: int = 60
    extra_headers: Optional[Dict[str, str]] = None
    force_json_output: bool = True
    disable_thinking: bool = True

    @classmethod
    def from_env(cls) -> "DeepSeekInterpreter":
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is missing")
        return cls(api_key=key, model=model)
