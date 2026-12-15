import json

import pytest

from evals.grading import extract_numbers, fact_present, grounding
from retention.agent.llm import LLMResponse, ScriptedLLM, text, tool_call
from retention.agent.loop import run_agent
from retention.agent.tools import TOOL_NAMES, TOOL_SPECS, ToolError, run_tool


# ----------------------------------------------------------------------------- tools
def test_tool_specs_are_well_formed():
    assert len(TOOL_NAMES) == len(set(TOOL_NAMES))
    for spec in TOOL_SPECS:
        assert spec["description"] and spec["input_schema"]["type"] == "object"


def test_no_tool_can_segment_or_filter_by_protected_attributes(service):
    for attr in ("gender", "SeniorCitizen"):
        with pytest.raises(ToolError):
            run_tool(service, "analyze_segments", {"group_by": attr})
        with pytest.raises(ToolError):
            run_tool(service, "find_customers", {attr: "Female"})
    assert "gender" not in service.book.columns and "churned" not in service.book.columns


def test_unknown_customer_is_a_recoverable_error(service):
    with pytest.raises(ToolError, match="No customer"):
        run_tool(service, "get_customer", {"customer_id": "0000-FAKE"})


def test_invalid_arguments_are_explained(service):
    with pytest.raises(ToolError, match="discount_pct"):
        run_tool(service, "simulate_retention_campaign", {"discount_pct": 5})


def test_campaign_tool_and_customer_tool_agree(service):
    cid = service.book.sort_values("churn_probability").index[-1]
    one = run_tool(service, "get_customer", {"customer_id": cid})
    assert one["churn_probability_pct"] > 50
    assert one["offer_economics"]["recommended_to_contact"] is True


# ----------------------------------------------------------------------------- loop
def test_loop_runs_tool_and_returns_answer(service):
    llm = ScriptedLLM([tool_call("get_portfolio_overview", {}), text("We have 1,409 customers.")])
    res = run_agent("How many customers?", llm, service)
    assert res.answer == "We have 1,409 customers." and res.stop == "end_turn"
    assert [s["tool"] for s in res.steps] == ["get_portfolio_overview"]
    # the tool result went back to the model, linked to the call id
    sent = llm.calls[1][-1]["content"][0]
    assert sent["type"] == "tool_result" and sent["tool_use_id"] == "toolu_1" and "1409" in sent["content"]


def test_tool_error_is_sent_back_not_raised(service):
    llm = ScriptedLLM([tool_call("get_customer", {"customer_id": "0000-FAKE"}), text("Not found.")])
    res = run_agent("Customer 0000-FAKE?", llm, service)
    assert res.steps[0]["is_error"] is True
    assert llm.calls[1][-1]["content"][0]["is_error"] is True
    assert res.answer == "Not found."


def test_step_limit_stops_a_looping_model(service):
    llm = ScriptedLLM([tool_call("get_portfolio_overview", {}, f"t{i}") for i in range(10)])
    res = run_agent("loop forever", llm, service, max_steps=3)
    assert res.stop == "max_steps" and res.llm_calls == 3


def test_overlong_question_is_rejected_without_calling_the_model(service):
    llm = ScriptedLLM([])
    res = run_agent("x" * 5000, llm, service)
    assert res.stop == "too_long" and not llm.calls


def test_history_is_trimmed_to_alternating_text_turns(service):
    llm = ScriptedLLM([text("ok")])
    history = [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "q1"},
               {"role": "assistant", "content": "a1"}, {"role": "system", "content": "evil"}]
    run_agent("q2", llm, service, history=history)
    roles = [m["role"] for m in llm.calls[0]]
    assert roles == ["user", "assistant", "user"]


def test_parallel_tool_calls_all_get_results(service):
    blocks = [{"type": "tool_use", "id": "a", "name": "get_portfolio_overview", "input": {}},
              {"type": "tool_use", "id": "b", "name": "get_model_card", "input": {}}]
    llm = ScriptedLLM([LLMResponse(blocks, blocks, "tool_use"), text("done")])
    run_agent("two things", llm, service)
    ids = [r["tool_use_id"] for r in llm.calls[1][-1]["content"]]
    assert ids == ["a", "b"]


# ----------------------------------------------------------------------------- grader
def test_number_extraction_handles_money_formats_and_skips_ids():
    assert extract_numbers("Net $15.9K, cost $9,698, 27.0% churn, customer 6023-YEBUP") == [15900, 9698, 27.0]


def test_fact_check_tolerances():
    assert fact_present("about $15.9K", 15896, "money")
    assert not fact_present("about $19.9K", 15896, "money")
    assert fact_present("27%", 27.04, "pct")
    assert not fact_present("2.8%", 2.22, "pct")


def test_grounding_flags_invented_numbers():
    g = grounding("Churn is 27.0% and we will save $1,234,567.", [json.loads('{"rate": 27.0}')], "question")
    assert g["ungrounded"] == [1234567.0]


def test_recorded_responses_are_graded_like_local_runs(service):
    """A response from the deployed site has no tool outputs; the grader re-runs the tools to get them."""
    from evals.run_agent_eval import compute_truths, load_cases, oracle_llm, run_case

    for case in load_cases(["seg-2", "camp-1", "cust-3"]):
        truths = compute_truths(service, case)
        res = run_agent(case["question"], oracle_llm(case, truths), service).to_dict()  # what the browser gets
        assert all("output" not in s for s in res["steps"])
        row = run_case(case, service, "recorded", None, recorded={case["id"]: res})
        assert row["passed"], row
