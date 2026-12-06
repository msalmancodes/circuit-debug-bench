"""OpenAI-compatible chat client for free-tier providers (stdlib only).

* One client per provider config; a shared per-provider limiter enforces the RPM cap across
  all worker threads.
* 429 / 5xx / timeouts are retried with Retry-After or exponential back-off; if the provider
  keeps refusing for `max_wait_s`, QuotaExhausted is raised so the run stops cleanly and can
  be resumed later (finished trials are never redone).
* Two tool-calling modes:
    native - OpenAI `tools` / `tool_calls` (Gemini, Mistral, NVIDIA NIM, Groq, OpenRouter ...)
    json   - for models without function calling: the model answers with one JSON object
             {"tool": ..., "arguments": {...}}; results come back as plain user messages.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

HERE = Path(__file__).resolve().parent


class QuotaExhausted(RuntimeError):
    """Provider kept rate-limiting for too long (daily quota hit?). Resume the run later."""


class ProviderError(RuntimeError):
    """Non-retryable API error (bad model id, bad request, auth)."""


@dataclass
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    rpm: float = 10.0
    temperature: float = 0.7
    max_output_tokens: int = 8192
    tool_mode: str = "native"           # native | json
    extra_body: dict = field(default_factory=dict)
    price_in_per_mtok: float = 0.0      # USD per 1M input tokens (0 for free tiers)
    price_out_per_mtok: float = 0.0
    timeout_s: float = 300.0
    max_wait_s: float = 900.0
    notes: str = ""

    @property
    def tag(self) -> str:
        """Folder-safe id for results: provider + model."""
        return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{self.name}__{self.model}")


def load_env_file(path: Path = HERE / ".env") -> None:
    """Minimal KEY=VALUE loader so API keys can live in agent_eval/.env (git-ignored)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_providers(path: Path = HERE / "providers.json") -> dict[str, dict]:
    return json.loads(path.read_text())["providers"]


def provider_config(name: str, model: str | None = None, **overrides) -> ProviderConfig:
    raw = dict(load_providers()[name])
    raw.pop("comment", None)
    if model:
        raw["model"] = model
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return ProviderConfig(name=name, **raw)


@dataclass
class ChatResult:
    message: dict                   # assistant message to append to the history (as returned)
    content: str
    tool_calls: list[dict]          # [{"id", "name", "arguments" (dict), "raw_arguments" (str)}]
    prompt_tokens: int
    completion_tokens: int
    model: str                      # model id reported by the provider
    finish_reason: str | None
    latency_s: float


class _Limiter:
    _locks: ClassVar[dict[str, threading.Lock]] = {}
    _next: ClassVar[dict[str, float]] = {}
    _guard = threading.Lock()

    @classmethod
    def wait(cls, key: str, rpm: float) -> None:
        with cls._guard:
            lock = cls._locks.setdefault(key, threading.Lock())
        with lock:
            now = time.monotonic()
            t = cls._next.get(key, now)
            if t > now:
                time.sleep(t - now)
            cls._next[key] = max(t, now) + 60.0 / max(rpm, 0.01)


class ChatClient:
    def __init__(self, cfg: ProviderConfig):
        self.cfg = cfg
        self.api_key = os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else ""
        if cfg.api_key_env and not self.api_key:
            raise ProviderError(f"{cfg.name}: environment variable {cfg.api_key_env} is not set "
                                f"(export it, or put it in agent_eval/.env)")

    # -- HTTP ---------------------------------------------------------------------------
    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        url = self.cfg.base_url.rstrip("/") + path
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        waited, attempt = 0.0, 0
        while True:
            if body is not None:
                _Limiter.wait(self.cfg.name, self.cfg.rpm)
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                text = exc.read().decode(errors="replace")[:2000]
                if exc.code in (408, 409, 425, 429, 500, 502, 503, 504, 529):
                    delay = _retry_after(exc.headers.get("Retry-After")) or min(120.0, 5.0 * 2 ** attempt)
                else:
                    raise ProviderError(f"{self.cfg.name} HTTP {exc.code}: {text}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                text = str(exc)
                delay = min(120.0, 5.0 * 2 ** attempt)
            attempt += 1
            delay *= 1 + 0.2 * random.random()
            if waited + delay > self.cfg.max_wait_s:
                raise QuotaExhausted(f"{self.cfg.name}: still refused after {waited:.0f}s of retries "
                                     f"(last error: {text[:300]})")
            time.sleep(delay)
            waited += delay

    def list_models(self) -> list[str]:
        data = self._request("GET", "/models")
        items = data.get("data", data.get("models", []))
        return sorted(str(m.get("id", m.get("name"))) for m in items)

    # -- chat ---------------------------------------------------------------------------
    def chat(self, messages: list[dict], tools: list[dict] | None) -> ChatResult:
        body = {"model": self.cfg.model, "messages": messages,
                "temperature": self.cfg.temperature, "max_tokens": self.cfg.max_output_tokens}
        if tools and self.cfg.tool_mode == "native":
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(self.cfg.extra_body)
        t0 = time.monotonic()
        data = self._request("POST", "/chat/completions", body)
        latency = time.monotonic() - t0
        if not data.get("choices"):
            raise ProviderError(f"{self.cfg.name}: response without choices: {json.dumps(data)[:500]}")
        choice = data["choices"][0]
        msg = {k: v for k, v in (choice.get("message") or {}).items() if v is not None}
        msg["role"] = "assistant"
        content = msg.get("content") or ""
        if isinstance(content, list):  # some providers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        calls = []
        if self.cfg.tool_mode == "native":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                raw = fn.get("arguments") or "{}"
                calls.append({"id": tc.get("id") or f"call_{len(calls)}", "name": fn.get("name", ""),
                              "arguments": _parse_args(raw), "raw_arguments": raw})
        else:
            parsed = parse_json_action(content)
            if parsed:
                calls.append({"id": "json_call", "name": parsed[0], "arguments": parsed[1],
                              "raw_arguments": json.dumps(parsed[1])})
        usage = data.get("usage") or {}
        return ChatResult(msg, content, calls, int(usage.get("prompt_tokens") or 0),
                          int(usage.get("completion_tokens") or 0), str(data.get("model") or self.cfg.model),
                          choice.get("finish_reason"), latency)


def _retry_after(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {"_value": val}
    except json.JSONDecodeError:
        return {"_unparsed": raw}


def parse_json_action(text: str):
    """Find {"tool": ..., "arguments": {...}} in a reply (fenced or bare)."""
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if not candidates:
        start = text.find("{")
        if start >= 0:
            candidates = [text[start:text.rfind("}") + 1]]
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "tool" in obj:
            args = obj.get("arguments", {})
            return str(obj["tool"]), (args if isinstance(args, dict) else {})
    return None
