"""FastAPI app: JSON endpoints for the dashboard, the agent endpoint, and the static web UI.

Run locally:  uvicorn retention.api.main:app --reload --port 7860
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from ..agent.llm import LLM, api_key_available
from ..agent.loop import MAX_QUESTION_CHARS, run_agent
from ..agent.tools import CampaignArgs, FindArgs, SegmentArgs
from ..config import AGENT_DAILY_CAP, AGENT_MODEL, AGENT_RATE_PER_MIN, FIGURES
from ..service import SEGMENT_COLUMNS, NotFoundError, RetentionService, get_service
from .ratelimit import RateLimiter

log = logging.getLogger("retention.api")
STATIC = Path(__file__).parent / "static"


class Turn(BaseModel):
    role: str
    content: str = Field(..., max_length=MAX_QUESTION_CHARS * 2)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=20)


class CurveRequest(BaseModel):
    discount_pct: float | None = Field(None, gt=0, le=0.9)
    offer_months: int | None = Field(None, ge=1, le=24)
    save_rate: float | None = Field(None, gt=0, lt=1)
    contact_cost: float | None = Field(None, ge=0, le=500)


def _default_llm_factory() -> LLM | None:
    if not api_key_available():
        return None
    from ..agent.llm import AnthropicLLM

    return AnthropicLLM()


def create_app(service: RetentionService | None = None,
               llm_factory: Callable[[], LLM | None] = _default_llm_factory,
               limiter: RateLimiter | None = None) -> FastAPI:
    app = FastAPI(title="Telco Retention Agent", version="1.0.0",
                  description="Churn model + offer economics + a tool-using AI analyst.")
    state: dict = {"service": service, "llm": None, "llm_loaded": False}
    limiter = limiter or RateLimiter(AGENT_RATE_PER_MIN, AGENT_DAILY_CAP)

    def svc() -> RetentionService:
        if state["service"] is None:
            state["service"] = get_service()
        return state["service"]

    def llm() -> LLM | None:
        if not state["llm_loaded"]:
            state["llm"], state["llm_loaded"] = llm_factory(), True
        return state["llm"]

    # ------------------------------------------------------------------ data endpoints
    @app.get("/api/health")
    def health():
        return {"status": "ok", "customers": int(len(svc().book))}

    @app.get("/api/meta")
    def meta():
        model = llm()
        return {
            "agent_enabled": model is not None,
            "agent_model": getattr(model, "model", AGENT_MODEL) if model else None,
            "questions_left_today": limiter.remaining_today,
            "assumptions": svc().assumptions.to_dict(),
            "segment_options": SEGMENT_COLUMNS,
            "model": svc().metrics["selection"]["chosen_name"],
        }

    @app.get("/api/overview")
    def overview():
        return svc().overview()

    @app.get("/api/segments/{group_by}")
    def segments(group_by: str):
        try:
            SegmentArgs(group_by=group_by)
        except ValidationError:
            raise HTTPException(400, f"group_by must be one of {list(SEGMENT_COLUMNS)}")
        return svc().segments(group_by)

    @app.post("/api/customers/search")
    def search(args: FindArgs):
        return svc().find_customers(sort_by=args.sort_by, limit=args.limit, **args.filters())

    @app.get("/api/customers/{customer_id}")
    def customer(customer_id: str):
        try:
            return svc().customer(customer_id)
        except NotFoundError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/campaign/simulate")
    def simulate(args: CampaignArgs):
        return svc().simulate(discount_pct=args.discount_pct, offer_months=args.offer_months, save_rate=args.save_rate,
                              contact_cost=args.contact_cost, budget=args.budget, max_customers=args.max_customers,
                              only_positive_value=args.only_positive_value, **args.filters())

    @app.post("/api/campaign/profit-curve")
    def curve(args: CurveRequest):
        return {"points": svc().profit_curve(**args.model_dump())}

    @app.get("/api/model-card")
    def model_card():
        return svc().model_card()

    # ------------------------------------------------------------------ agent
    @app.post("/api/agent/chat")
    def chat(req: ChatRequest, request: Request):
        model = llm()
        if model is None:
            raise HTTPException(503, "The AI analyst is turned off in this deployment (no API key configured). "
                                     "The simulator and dashboards still work.")
        ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
              or (request.client.host if request.client else "unknown"))
        allowed, why = limiter.check(ip)
        if not allowed:
            raise HTTPException(429, why)
        try:
            res = run_agent(req.question, model, svc(), history=[t.model_dump() for t in req.history])
        except Exception as e:  # upstream API errors, timeouts
            log.exception("agent failed")
            raise HTTPException(502, f"The AI analyst is unavailable right now ({type(e).__name__}). Please retry.")
        return res.to_dict()

    # ------------------------------------------------------------------ web UI
    if FIGURES.exists():
        app.mount("/figures", StaticFiles(directory=FIGURES), name="figures")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
