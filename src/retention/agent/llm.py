"""LLM clients behind one small interface, so the agent loop can run on the live model or on a script.

`content` holds normalized blocks the loop reads ({"type": "text"} / {"type": "tool_use"}).
`raw_content` is what goes back into the conversation history unchanged. For the Anthropic API
that includes thinking blocks, which must be passed back unchanged during tool use.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..config import AGENT_EFFORT, AGENT_MODEL


@dataclass
class LLMResponse:
    content: list[dict]
    raw_content: Any
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    model: str

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class AnthropicLLM:
    """The live model via the Anthropic Messages API (tool use, adaptive thinking at a chosen effort)."""

    def __init__(self, model: str = AGENT_MODEL, effort: str = AGENT_EFFORT, api_key: str | None = None,
                 max_tokens: int = 8000, timeout: float = 90.0, client=None):
        import anthropic

        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = client or anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
                                                    timeout=timeout, max_retries=2)

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            messages=messages,
            output_config={"effort": self.effort},
        )
        blocks: list[dict] = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input or {})})
        usage = resp.usage
        return LLMResponse(blocks, resp.content, resp.stop_reason or "end_turn",
                           int(getattr(usage, "input_tokens", 0) or 0), int(getattr(usage, "output_tokens", 0) or 0))


@dataclass
class ScriptedLLM:
    """Returns pre-written responses in order. Used in tests to drive the loop deterministically."""

    responses: list[LLMResponse]
    model: str = "scripted"
    calls: list[list[dict]] = field(default_factory=list)

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if not self.responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)


def text(t: str, stop: str = "end_turn") -> LLMResponse:
    block = [{"type": "text", "text": t}]
    return LLMResponse(block, block, stop)


def tool_call(name: str, args: dict, call_id: str = "toolu_1") -> LLMResponse:
    block = [{"type": "tool_use", "id": call_id, "name": name, "input": args}]
    return LLMResponse(block, block, "tool_use")


def api_key_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
