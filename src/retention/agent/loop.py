"""The agent loop: ask the model, run the tools it calls, feed results back, repeat.

Guardrails in the loop (not just in the prompt):
- a hard cap on model calls (max_steps), so a confused model cannot loop forever;
- tool errors go back to the model as is_error results it can recover from;
- question and history length limits;
- a full trace of every tool call (input, output, timing) for the UI and the evals.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field

from ..config import AGENT_MAX_STEPS, PRICE_INPUT_PER_MTOK, PRICE_OUTPUT_PER_MTOK
from ..service import RetentionService
from .llm import LLM
from .prompts import SYSTEM_PROMPT
from .tools import TOOL_SPECS, ToolError, run_tool, to_tool_text

log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000
MAX_HISTORY_TURNS = 6


@dataclass
class AgentResult:
    answer: str
    stop: str
    steps: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""

    @property
    def est_cost_usd(self) -> float:
        return (self.input_tokens * PRICE_INPUT_PER_MTOK + self.output_tokens * PRICE_OUTPUT_PER_MTOK) / 1e6

    def to_dict(self, include_outputs: bool = False) -> dict:
        d = asdict(self)
        d["est_cost_usd"] = round(self.est_cost_usd, 5)
        if not include_outputs:  # the browser gets tool names and inputs, not tool outputs (errors excepted)
            d["steps"] = [{k: v for k, v in s.items() if k != "output" and (k != "preview" or s["is_error"])}
                          for s in self.steps]
        return d


def _history_messages(history: list[dict] | None) -> list[dict]:
    """Prior text turns only (no tool traces), alternating user/assistant, most recent kept."""
    msgs = []
    for turn in (history or [])[-2 * MAX_HISTORY_TURNS:]:
        role, content = turn.get("role"), str(turn.get("content", ""))[:MAX_QUESTION_CHARS]
        if role in ("user", "assistant") and content.strip():
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] += "\n\n" + content
            else:
                msgs.append({"role": role, "content": content})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    if msgs and msgs[-1]["role"] == "user":  # the new question must follow an assistant turn
        msgs.pop()
    return msgs


def run_agent(question: str, llm: LLM, service: RetentionService, history: list[dict] | None = None,
              max_steps: int = AGENT_MAX_STEPS) -> AgentResult:
    t_start = time.perf_counter()
    result = AgentResult(answer="", stop="", model=getattr(llm, "model", ""))
    question = (question or "").strip()
    if not question:
        result.answer, result.stop = "Please ask a question about customer retention.", "empty"
        return result
    if len(question) > MAX_QUESTION_CHARS:
        result.answer, result.stop = f"Please keep questions under {MAX_QUESTION_CHARS} characters.", "too_long"
        return result

    messages = [*_history_messages(history), {"role": "user", "content": question}]

    for _ in range(max_steps):
        resp = llm.create(SYSTEM_PROMPT, messages, TOOL_SPECS)
        result.llm_calls += 1
        result.input_tokens += resp.input_tokens
        result.output_tokens += resp.output_tokens
        messages.append({"role": "assistant", "content": resp.raw_content})

        calls = [b for b in resp.content if b["type"] == "tool_use"]
        if resp.stop_reason == "tool_use" and calls:
            tool_results = []
            for call in calls:
                t0 = time.perf_counter()
                step = {"tool": call["name"], "input": call.get("input") or {}}
                try:
                    output = run_tool(service, call["name"], call.get("input") or {})
                    content, step["is_error"], step["output"] = to_tool_text(output), False, output
                except ToolError as e:
                    content, step["is_error"] = str(e), True
                except Exception:  # a bug in a tool must not crash the conversation
                    log.exception("tool %s crashed", call["name"])
                    content, step["is_error"] = "The tool failed unexpectedly. Try a different approach.", True
                step["ms"] = round(1000 * (time.perf_counter() - t0), 1)
                step["preview"] = content[:300]
                result.steps.append(step)
                tool_results.append({"type": "tool_result", "tool_use_id": call["id"], "content": content,
                                     **({"is_error": True} if step["is_error"] else {})})
            messages.append({"role": "user", "content": tool_results})
            continue

        if resp.stop_reason == "pause_turn":
            continue

        answer = "\n".join(b["text"] for b in resp.content if b["type"] == "text").strip()
        if resp.stop_reason == "max_tokens":
            answer += "\n\n_(The answer was cut off. Try asking a narrower question.)_"
        result.answer = answer or "I wasn't able to produce an answer. Please try rephrasing."
        result.stop = resp.stop_reason
        break
    else:
        result.answer = ("I couldn't finish this within my step limit. Try splitting the question into smaller "
                         "parts, for example one segment or one offer at a time.")
        result.stop = "max_steps"

    result.latency_s = round(time.perf_counter() - t_start, 2)
    return result
