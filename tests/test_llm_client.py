"""The Anthropic API client path, tested offline: a fake HTTP transport stands in for the API.

Checks what we send (model, tools, effort, the assistant turn passed back unchanged with its
thinking block, tool_result linked by id) and that we parse what comes back.
"""
import json

import anthropic
import httpx2 as httpx  # the Anthropic SDK uses httpx2

from retention.agent.llm import AnthropicLLM
from retention.agent.loop import run_agent
from retention.config import AGENT_MODEL


def _message(content, stop):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": AGENT_MODEL,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 50}}


def test_agent_loop_against_fake_messages_api(service):
    sent = []
    replies = [
        _message([{"type": "thinking", "thinking": "Need the overview.", "signature": "sig-abc"},
                  {"type": "tool_use", "id": "toolu_9", "name": "get_portfolio_overview", "input": {}}], "tool_use"),
        _message([{"type": "text", "text": "There are 1,409 customers."}], "end_turn"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(sent) - 1])

    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = run_agent("How many customers?", AnthropicLLM(client=client), service)

    assert res.answer == "There are 1,409 customers."
    assert res.input_tokens == 2000 and res.output_tokens == 100
    first, second = sent
    assert first["model"] == AGENT_MODEL
    assert first["output_config"] == {"effort": "medium"}
    assert {t["name"] for t in first["tools"]} >= {"get_portfolio_overview", "simulate_retention_campaign"}
    # assistant turn passed back unchanged, thinking block (with signature) included
    assistant = second["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0]["type"] == "thinking" and assistant["content"][0]["signature"] == "sig-abc"
    # tool result linked to the call
    result = second["messages"][2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_9"
    assert json.loads(result["content"])["customers"] == 1409
