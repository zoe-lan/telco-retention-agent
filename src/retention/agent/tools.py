"""The agent's tools: JSON schemas for the LLM + validated, read-only implementations.

Design rules
- Every number the agent states must come from a tool. Tools do the math; the model explains.
- Tools are read-only. Nothing here can send, change or delete anything.
- Inputs are validated with pydantic. A bad call returns an error message the model can
  read and fix (is_error), instead of crashing the loop.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..service import SEGMENT_COLUMNS, NotFoundError, RetentionService

Contract = Literal["Month-to-month", "One year", "Two year"]
Internet = Literal["DSL", "Fiber optic", "No"]
Payment = Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
Tier = Literal["high", "medium", "low"]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Filters(_Args):
    contract: Contract | None = None
    internet_service: Internet | None = None
    payment_method: Payment | None = None
    risk_tier: Tier | None = None
    min_churn_probability: float | None = Field(None, ge=0, le=1)
    max_tenure_months: int | None = Field(None, ge=0, le=100)
    min_monthly_charges: float | None = Field(None, ge=0)

    def filters(self) -> dict:
        return {k: getattr(self, k) for k in Filters.model_fields}


class NoArgs(_Args):
    pass


class SegmentArgs(_Args):
    group_by: Literal[tuple(SEGMENT_COLUMNS)]  # type: ignore[valid-type]


class FindArgs(Filters):
    sort_by: Literal["churn_probability", "value_at_risk", "monthly_charges"] = "churn_probability"
    limit: int = Field(10, ge=1, le=25)


class CustomerArgs(_Args):
    customer_id: str = Field(..., min_length=3, max_length=20)


class CampaignArgs(Filters):
    discount_pct: float | None = Field(None, gt=0, le=0.9)
    offer_months: int | None = Field(None, ge=1, le=24)
    save_rate: float | None = Field(None, gt=0, lt=1)
    contact_cost: float | None = Field(None, ge=0, le=500)
    budget: float | None = Field(None, gt=0)
    max_customers: int | None = Field(None, ge=1)
    only_positive_value: bool = False


class PilotArgs(_Args):
    save_rate: float | None = Field(None, gt=0, lt=1)
    min_churn_probability: float | None = Field(None, ge=0, lt=1)


# ----------------------------------------------------------------------------- schemas
_FILTER_PROPS: dict[str, Any] = {
    "contract": {"type": "string", "enum": ["Month-to-month", "One year", "Two year"]},
    "internet_service": {"type": "string", "enum": ["DSL", "Fiber optic", "No"]},
    "payment_method": {"type": "string", "enum": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                                  "Credit card (automatic)"]},
    "risk_tier": {"type": "string", "enum": ["high", "medium", "low"],
                  "description": "high >= 50% churn probability, medium 25-50%, low < 25%."},
    "min_churn_probability": {"type": "number", "description": "Between 0 and 1, e.g. 0.6 for 60%."},
    "max_tenure_months": {"type": "integer", "description": "Only customers with at most this many months of tenure."},
    "min_monthly_charges": {"type": "number", "description": "Only customers whose monthly bill is at least this (USD)."},
}

TOOL_SPECS: list[dict] = [
    {
        "name": "get_portfolio_overview",
        "description": "Headline numbers for the current customer book: customer count, expected churn rate, "
                       "customers per risk tier, monthly revenue and 12-month value at risk. Use for any "
                       "'how are we doing overall' question.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "analyze_segments",
        "description": "Churn risk and value at risk broken down by one customer attribute, sorted from riskiest "
                       "segment down. Use to compare groups (contract types, payment methods, tenure bands...).",
        "input_schema": {
            "type": "object",
            "properties": {"group_by": {"type": "string", "enum": list(SEGMENT_COLUMNS),
                                        "description": "Attribute to segment by. tenure_band groups months as a customer."}},
            "required": ["group_by"],
            "additionalProperties": False,
        },
    },
    {
        "name": "find_customers",
        "description": "List customers matching filters, ranked by churn probability, value at risk or monthly "
                       "bill. Returns at most 25 rows plus the total number matching.",
        "input_schema": {
            "type": "object",
            "properties": {**_FILTER_PROPS,
                           "sort_by": {"type": "string", "enum": ["churn_probability", "value_at_risk", "monthly_charges"]},
                           "limit": {"type": "integer", "description": "1-25, default 10."}},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_customer",
        "description": "One customer's churn probability, the main reasons behind it (model explanation), "
                       "profile, and the economics of making them the retention offer.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string", "description": "Customer ID, e.g. 7590-VHVEG."}},
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "simulate_retention_campaign",
        "description": "Expected outcome of offering a discount to a target group: customers targeted, expected "
                       "customers saved, cost, net value, ROI and the save rate needed to break even. Customers are "
                       "ranked by expected value of the offer; budget or max_customers cut the list. Omitted offer "
                       "parameters use the defaults (20% discount, 3 months, 25% save rate, $5 contact cost).",
        "input_schema": {
            "type": "object",
            "properties": {
                **_FILTER_PROPS,
                "discount_pct": {"type": "number", "description": "Discount as a fraction, e.g. 0.2 for 20%."},
                "offer_months": {"type": "integer", "description": "How many months the discount lasts."},
                "save_rate": {"type": "number", "description": "Assumed share of would-be churners the offer keeps, 0-1."},
                "contact_cost": {"type": "number", "description": "Cost to contact one customer, USD."},
                "budget": {"type": "number", "description": "Maximum expected spend on offers + contact, USD."},
                "max_customers": {"type": "integer", "description": "Contact at most this many customers."},
                "only_positive_value": {"type": "boolean",
                                        "description": "If true, only target customers whose expected net value is "
                                                       "positive (the model's recommended policy)."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "plan_pilot_test",
        "description": "Sample size for a randomized pilot (offer vs. no-offer holdout) that would measure the real "
                       "save rate, and whether the eligible pool is big enough.",
        "input_schema": {
            "type": "object",
            "properties": {
                "save_rate": {"type": "number", "description": "Smallest save rate worth detecting, 0-1. Default 0.25."},
                "min_churn_probability": {"type": "number", "description": "Pilot pool: customers at or above this "
                                                                           "churn probability. Default 0.5."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_model_card",
        "description": "How the churn model was built and how well it works: accuracy metrics, calibration, "
                       "comparison with a rule of thumb, main drivers, excluded attributes and limitations.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]

TOOL_NAMES = [t["name"] for t in TOOL_SPECS]


# ----------------------------------------------------------------------------- dispatch
class ToolError(Exception):
    """An error the model should see and can recover from."""


def run_tool(service: RetentionService, name: str, raw_input: dict) -> dict:
    try:
        if name == "get_portfolio_overview":
            NoArgs(**raw_input)
            return service.overview()
        if name == "analyze_segments":
            a = SegmentArgs(**raw_input)
            return service.segments(a.group_by)
        if name == "find_customers":
            a = FindArgs(**raw_input)
            return service.find_customers(sort_by=a.sort_by, limit=a.limit, **a.filters())
        if name == "get_customer":
            a = CustomerArgs(**raw_input)
            return service.customer(a.customer_id)
        if name == "simulate_retention_campaign":
            a = CampaignArgs(**raw_input)
            return service.simulate(discount_pct=a.discount_pct, offer_months=a.offer_months, save_rate=a.save_rate,
                                    contact_cost=a.contact_cost, budget=a.budget, max_customers=a.max_customers,
                                    only_positive_value=a.only_positive_value, **a.filters())
        if name == "plan_pilot_test":
            a = PilotArgs(**raw_input)
            return service.pilot(save_rate=a.save_rate, min_churn_probability=a.min_churn_probability)
        if name == "get_model_card":
            NoArgs(**raw_input)
            return service.model_card()
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'input'}: {err['msg']}" for err in e.errors())
        raise ToolError(f"Invalid input for {name}: {problems}") from e
    except NotFoundError as e:
        raise ToolError(str(e)) from e
    except ValueError as e:
        raise ToolError(f"{name} failed: {e}") from e
    raise ToolError(f"Unknown tool '{name}'. Available tools: {', '.join(TOOL_NAMES)}")


def to_tool_text(result: dict) -> str:
    return json.dumps(result, default=str, separators=(",", ":"))
