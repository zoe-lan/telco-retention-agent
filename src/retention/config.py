"""Paths, constants and the business assumptions every number in the app depends on.

The assumptions are deliberately in one place: they drive the ROI simulator, the
targeting policy and the agent's answers, so a reviewer can see (and change) them.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(os.environ.get("RETENTION_ROOT", Path(__file__).resolve().parents[2]))
DATA_RAW = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RANDOM_STATE = 42
TARGET = "churned"
ID_COL = "customerID"

# Risk tiers used in the UI and by the agent (calibrated probability of churn).
HIGH_RISK = 0.50
MEDIUM_RISK = 0.25

# Columns kept out of the model on purpose (see docs/DECISIONS.md, "Protected attributes").
# They are still used for the fairness audit in the model report.
PROTECTED_COLS = ["gender", "SeniorCitizen"]


@dataclass(frozen=True)
class BusinessAssumptions:
    """Retention economics. All money is in USD per customer.

    value of keeping a customer  = monthly_charges * horizon_months * contribution_margin
    cost of the offer            = monthly_charges * discount_pct * offer_months
    """

    horizon_months: int = 12  # how far ahead we count the value of a saved customer
    contribution_margin: float = 0.50  # share of revenue that is profit after variable costs
    save_rate: float = 0.25  # share of would-be churners the offer keeps (UNKNOWN: test it)
    discount_pct: float = 0.20  # discount on the monthly bill
    offer_months: int = 3  # how long the discount lasts
    contact_cost: float = 5.0  # cost of reaching one customer (agent time, SMS, etc.)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_ASSUMPTIONS = BusinessAssumptions()

# Agent / API settings (overridable with environment variables).
AGENT_MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
AGENT_EFFORT = os.environ.get("AGENT_EFFORT", "medium")  # low | medium | high
AGENT_MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "8"))
AGENT_RATE_PER_MIN = int(os.environ.get("AGENT_RATE_PER_MIN", "6"))  # per visitor IP
AGENT_DAILY_CAP = int(os.environ.get("AGENT_DAILY_CAP", "300"))  # all visitors together
# USD per million tokens, used only to estimate cost in traces and evals.
PRICE_INPUT_PER_MTOK = float(os.environ.get("PRICE_INPUT_PER_MTOK", "2.0"))
PRICE_OUTPUT_PER_MTOK = float(os.environ.get("PRICE_OUTPUT_PER_MTOK", "10.0"))
