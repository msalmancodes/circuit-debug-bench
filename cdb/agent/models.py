"""Model clients. Every client takes the conversation in Bedrock Converse format and returns one
assistant message (``Reply``); the loop never sees provider-specific formats.

  BedrockModel   the Bedrock Converse API (one tool-calling format for every provider)
  ScriptedModel  replays fixed tool calls; for offline runs and tests (no AWS, no cost)
"""

from __future__ import annotations

import copy
import itertools
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

CACHE_POINT = {"cachePoint": {"type": "default"}}


@dataclass
class Usage:
    input_tokens: int = 0       # uncached input
    output_tokens: int = 0      # includes reasoning tokens
    cache_read: int = 0
    cache_write: int = 0

    def __iadd__(self, other: "Usage") -> "Usage":
        for k in asdict(self):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        return self


@dataclass
class Price:
    """US dollars per million tokens."""
    input: float
    output: float
    cache_read: float = 0.0
    cache_write: float = 0.0

    def cost(self, u: Usage) -> float:
        return (u.input_tokens * self.input + u.output_tokens * self.output
                + u.cache_read * self.cache_read + u.cache_write * self.cache_write) / 1e6


@dataclass
class Reply:
    message: dict               # {"role": "assistant", "content": [...]}, appended to the history
    stop_reason: str
    usage: Usage
    latency_s: float = 0.0

    @property
    def tool_uses(self) -> list[dict]:
        return [b["toolUse"] for b in self.message.get("content", []) if "toolUse" in b]

    @property
    def text(self) -> str:
        return "\n".join(b["text"] for b in self.message.get("content", []) if "text" in b)


class BedrockModel:
    def __init__(self, key: str, model_id: str, *, region: str, prompt_cache: bool = True,
                 request_fields: dict | None = None, timeout_s: float = 300, client=None):
        self.key = key
        self.model_id = model_id
        self.prompt_cache = prompt_cache
        self.request_fields = dict(request_fields or {})
        if client is None:
            import boto3
            from botocore.config import Config
            client = boto3.client("bedrock-runtime", region_name=region, config=Config(
                retries={"max_attempts": 10, "mode": "adaptive"},
                read_timeout=timeout_s, connect_timeout=30))
        self.client = client

    def request(self, system: str, messages: list[dict], tools: list[dict],
                max_tokens: int) -> dict:
        """The Converse request. With prompt caching, cache points go after the tools, after the
        system prompt and at the end of the newest user message, so each turn re-reads the
        previous turns from the cache."""
        sys_blocks = [{"text": system}]
        tool_list = [{"toolSpec": t} for t in tools]
        msgs = messages
        if self.prompt_cache:
            sys_blocks.append(CACHE_POINT)
            tool_list.append(CACHE_POINT)
            msgs = copy.deepcopy(messages)
            msgs[-1]["content"].append(CACHE_POINT)
        req = {"modelId": self.model_id, "system": sys_blocks, "messages": msgs,
               "toolConfig": {"tools": tool_list},
               "inferenceConfig": {"maxTokens": max_tokens}}
        if self.request_fields:
            req["additionalModelRequestFields"] = self.request_fields
        return req

    def complete(self, system: str, messages: list[dict], tools: list[dict],
                 max_tokens: int) -> Reply:
        t0 = time.monotonic()
        resp = self.client.converse(**self.request(system, messages, tools, max_tokens))
        u = resp.get("usage") or {}
        usage = Usage(u.get("inputTokens", 0), u.get("outputTokens", 0),
                      u.get("cacheReadInputTokens", 0), u.get("cacheWriteInputTokens", 0))
        return Reply(resp["output"]["message"], resp.get("stopReason", ""), usage,
                     time.monotonic() - t0)


Step = Callable[[list[dict]], list[dict]]   # conversation so far -> assistant content blocks


@dataclass
class ScriptedModel:
    """Replays ``steps`` in order; each step is a list of content blocks or a function of the
    conversation that returns one. Usage is a rough characters/4 estimate."""
    steps: list
    key: str = "scripted"
    model_id: str = "scripted"
    calls: int = field(default=0, init=False)

    def complete(self, system: str, messages: list[dict], tools: list[dict],
                 max_tokens: int) -> Reply:
        if self.calls >= len(self.steps):
            content = [{"text": "(script finished)"}]
        else:
            step = self.steps[self.calls]
            content = step(messages) if callable(step) else copy.deepcopy(step)
        self.calls += 1
        n_in = (len(system) + len(str(messages))) // 4
        n_out = len(str(content)) // 4
        stop = "tool_use" if any("toolUse" in b for b in content) else "end_turn"
        return Reply({"role": "assistant", "content": content}, stop, Usage(n_in, n_out))


_CALL_IDS = itertools.count(1)


def tool_call(name: str, args: dict, call_id: str | None = None) -> dict:
    """A toolUse content block (for scripts and tests)."""
    return {"toolUse": {"toolUseId": call_id or f"call-{next(_CALL_IDS)}",
                        "name": name, "input": args}}
