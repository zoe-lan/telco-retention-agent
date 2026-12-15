import pytest
from fastapi.testclient import TestClient

from retention.agent.llm import ScriptedLLM, text, tool_call
from retention.api.main import create_app
from retention.api.ratelimit import RateLimiter


@pytest.fixture()
def client_no_agent(service):
    return TestClient(create_app(service=service, llm_factory=lambda: None))


def test_ui_and_data_endpoints(client_no_agent):
    c = client_no_agent
    assert c.get("/").status_code == 200
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.get("/api/overview").json()["customers"] > 1000
    assert c.get("/api/segments/Contract").json()["segments"][0]["segment"] == "Month-to-month"
    assert c.get("/api/segments/gender").status_code == 400
    assert c.get("/api/customers/0000-FAKE").status_code == 404
    r = c.post("/api/campaign/simulate", json={"risk_tier": "high", "discount_pct": 0.2})
    assert r.status_code == 200 and r.json()["customers_targeted"] > 0
    assert c.post("/api/campaign/simulate", json={"discount_pct": 3}).status_code == 422
    assert len(c.post("/api/campaign/profit-curve", json={}).json()["points"]) > 10


def test_agent_disabled_without_key(client_no_agent):
    assert client_no_agent.get("/api/meta").json()["agent_enabled"] is False
    assert client_no_agent.post("/api/agent/chat", json={"question": "hi"}).status_code == 503


def test_agent_chat_and_rate_limit(service):
    script = [tool_call("get_portfolio_overview", {}), text("Fine.")] * 3
    llm = ScriptedLLM(script)
    app = create_app(service=service, llm_factory=lambda: llm, limiter=RateLimiter(per_minute=2, daily_cap=100))
    c = TestClient(app)
    r = c.post("/api/agent/chat", json={"question": "How are we doing?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Fine." and body["steps"][0]["tool"] == "get_portfolio_overview"
    assert "output" not in body["steps"][0]  # raw tool outputs are not sent to the browser
    assert "model" not in body and "agent_model" not in c.get("/api/meta").json()
    assert c.post("/api/agent/chat", json={"question": "again"}).status_code == 200
    assert c.post("/api/agent/chat", json={"question": "third"}).status_code == 429


def test_daily_cap():
    lim = RateLimiter(per_minute=100, daily_cap=2)
    assert lim.check("a")[0] and lim.check("b")[0]
    assert lim.check("c") == (False, "The demo has reached its daily question limit. Please come back tomorrow.")
