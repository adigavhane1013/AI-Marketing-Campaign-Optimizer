"""Groq LLM client wrapper with bounded retries, rate-limit handling, and usage tracking."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

from utils.usage import UsageTracker

_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(_ENV_PATH)


def get_model_config() -> Dict[str, str]:
    return {
        "text_model": os.getenv("TEXT_MODEL", "openai/gpt-oss-20b"),
        "vision_model": os.getenv("VISION_MODEL", "qwen/qwen3.8-27b"),
    }


class GroqLLMClient:
    """Reusable Groq API client with bounded retries and usage tracking."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        text_model: Optional[str] = None,
        vision_model: Optional[str] = None,
        tracker: Optional[UsageTracker] = None,
        max_retries: int = 3,
    ) -> None:
        key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        if not key:
            raise ValueError("GROQ_API_KEY is not configured.")
        self._client = Groq(api_key=key)
        cfg = get_model_config()
        self.text_model = text_model or cfg["text_model"]
        self.vision_model = vision_model or cfg["vision_model"]
        self.tracker = tracker or UsageTracker()
        self.max_retries = max_retries

    def chat_text(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 800,
        temperature: float = 0.0,
    ) -> str:
        return self._call_with_retry(self.text_model, messages, max_tokens, temperature, kind="text")

    def chat_vision(
        self,
        prompt: str,
        images_bytes: List[bytes],
        max_tokens: int = 600,
        temperature: float = 0.0,
    ) -> str:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img_b in images_bytes:
            b64 = base64.b64encode(img_b).decode("utf-8")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        messages = [{"role": "user", "content": content}]
        return self._call_with_retry(self.vision_model, messages, max_tokens, temperature, kind="vision")

    def _call_with_retry(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        kind: str = "text",
    ) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.perf_counter()
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                dt = time.perf_counter() - t0
                usage = getattr(resp, "usage", None)
                self.tracker.record(
                    model=model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    latency_s=dt,
                    kind=kind,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f"Groq API call failed after {self.max_retries} attempts: {last_err}") from last_err


def parse_json_response(text: str) -> Any:
    """Extract and parse JSON from a model response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)
