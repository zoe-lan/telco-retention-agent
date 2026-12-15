"""RetentionService: the read-only business API that both the web endpoints and the agent tools call.

One place computes every number, so the dashboard and the agent can never disagree.
Protected attributes and the held-out churn outcome are dropped on load: no tool can
see or filter by them.
"""
from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd

from . import business
from .config import ARTIFACTS, DEFAULT_ASSUMPTIONS, HIGH_RISK, MEDIUM_RISK, PROTECTED_COLS, TARGET, BusinessAssumptions

SEGMENT_COLUMNS = {
    "Contract": "contract type",
    "InternetService": "internet service type",
    "PaymentMethod": "payment method",
    "tenure_band": "tenure band",
    "risk_tier": "risk tier",
    "PaperlessBilling": "paperless billing",
    "TechSupport": "tech support add-on",
    "OnlineSecurity": "online security add-on",
    "Partner": "has a partner",
    "Dependents": "has dependents",
}

PROFILE_FIELDS = ["Contract", "tenure", "MonthlyCharges", "InternetService", "PaymentMethod", "PaperlessBilling",
                  "TechSupport", "OnlineSecurity", "StreamingTV", "StreamingMovies", "Partner", "Dependents"]


class NotFoundError(LookupError):
    pass


class RetentionService:
    def __init__(self, book: pd.DataFrame, metrics: dict, assumptions: BusinessAssumptions = DEFAULT_ASSUMPTIONS):
        self.assumptions = assumptions
        self.metrics = metrics
        drop = [c for c in [*PROTECTED_COLS, TARGET] if c in book.columns]
        self.book = book.drop(columns=drop).set_index("customerID", drop=False)
        self.book.index.name = None

    @classmethod
    def from_artifacts(cls, path=ARTIFACTS) -> "RetentionService":
        book = pd.read_csv(path / "book.csv", dtype={"customerID": str})
        metrics = json.loads((path / "metrics.json").read_text())
        return cls(book, metrics)

    # ------------------------------------------------------------------ helpers
    def _assumptions(self, **overrides) -> BusinessAssumptions:
        clean = {k: v for k, v in overrides.items() if v is not None}
        return replace(self.assumptions, **clean)

    def _value_at_risk(self, df: pd.DataFrame) -> float:
        return float((df["churn_probability"] * business.value_if_saved(df["MonthlyCharges"], self.assumptions)).sum())

    def filter_book(self, contract: str | None = None, internet_service: str | None = None,
                    payment_method: str | None = None, risk_tier: str | None = None,
                    min_churn_probability: float | None = None, max_tenure_months: int | None = None,
                    min_monthly_charges: float | None = None) -> pd.DataFrame:
        df = self.book
        if contract:
            df = df[df["Contract"] == contract]
        if internet_service:
            df = df[df["InternetService"] == internet_service]
        if payment_method:
            df = df[df["PaymentMethod"] == payment_method]
        if risk_tier:
            df = df[df["risk_tier"] == risk_tier]
        if min_churn_probability is not None:
            df = df[df["churn_probability"] >= min_churn_probability]
        if max_tenure_months is not None:
            df = df[df["tenure"] <= max_tenure_months]
        if min_monthly_charges is not None:
            df = df[df["MonthlyCharges"] >= min_monthly_charges]
        return df

    # ------------------------------------------------------------------ queries
    def overview(self) -> dict:
        b = self.book
        tiers = b["risk_tier"].value_counts()
        return {
            "customers": int(len(b)),
            "expected_churn_rate_pct": round(100 * float(b["churn_probability"].mean()), 1),
            "expected_churners": round(float(b["churn_probability"].sum()), 0),
            "monthly_revenue": round(float(b["MonthlyCharges"].sum()), 0),
            "expected_value_at_risk_12m": round(self._value_at_risk(b), 0),
            "risk_tiers": {t: int(tiers.get(t, 0)) for t in ("high", "medium", "low")},
            "risk_tier_definitions": {"high": f">= {HIGH_RISK:.0%}", "medium": f"{MEDIUM_RISK:.0%}-{HIGH_RISK:.0%}",
                                      "low": f"< {MEDIUM_RISK:.0%}"},
            "recommended_policy_contacts": int(b["policy_contact"].sum()),
            "note": "Value at risk = churn probability x 12 months of contribution margin (50% of revenue).",
        }

    def segments(self, group_by: str) -> dict:
        if group_by not in SEGMENT_COLUMNS:
            raise ValueError(f"group_by must be one of {sorted(SEGMENT_COLUMNS)}")
        b = self.book
        rows = []
        for value, g in b.groupby(group_by):
            rows.append({
                "segment": str(value),
                "customers": int(len(g)),
                "share_of_customers_pct": round(100 * len(g) / len(b), 1),
                "avg_churn_probability_pct": round(100 * float(g["churn_probability"].mean()), 1),
                "high_risk_customers": int((g["risk_tier"] == "high").sum()),
                "avg_monthly_charges": round(float(g["MonthlyCharges"].mean()), 2),
                "expected_value_at_risk_12m": round(self._value_at_risk(g), 0),
            })
        rows.sort(key=lambda r: r["avg_churn_probability_pct"], reverse=True)
        return {"group_by": group_by, "label": SEGMENT_COLUMNS[group_by], "segments": rows,
                "overall_avg_churn_probability_pct": round(100 * float(b["churn_probability"].mean()), 1)}

    def find_customers(self, sort_by: str = "churn_probability", limit: int = 10, **filters) -> dict:
        df = self.filter_book(**filters)
        if sort_by == "value_at_risk":
            key = df["churn_probability"] * df["MonthlyCharges"]
        elif sort_by == "monthly_charges":
            key = df["MonthlyCharges"]
        else:
            key = df["churn_probability"]
        df = df.assign(_k=key).sort_values("_k", ascending=False)
        limit = max(1, min(int(limit), 25))
        rows = [{
            "customer_id": r.customerID,
            "churn_probability_pct": round(100 * r.churn_probability, 1),
            "risk_tier": r.risk_tier,
            "monthly_charges": round(r.MonthlyCharges, 2),
            "tenure_months": int(r.tenure),
            "contract": r.Contract,
            "expected_value_at_risk_12m": round(float(r.churn_probability * business.value_if_saved([r.MonthlyCharges], self.assumptions)[0]), 0),
        } for r in df.head(limit).itertuples()]
        return {"matching_customers": int(len(df)), "returned": len(rows), "sorted_by": sort_by, "customers": rows}

    def customer(self, customer_id: str) -> dict:
        cid = customer_id.strip().upper()
        if cid not in self.book.index:
            raise NotFoundError(f"No customer with ID '{customer_id}' in the current customer book.")
        r = self.book.loc[cid]
        a = self.assumptions
        p, m = float(r["churn_probability"]), float(r["MonthlyCharges"])
        return {
            "customer_id": cid,
            "churn_probability_pct": round(100 * p, 1),
            "risk_tier": r["risk_tier"],
            "profile": {k: (int(r[k]) if k == "tenure" else (round(float(r[k]), 2) if k == "MonthlyCharges" else r[k]))
                        for k in PROFILE_FIELDS},
            "drivers": json.loads(r["top_drivers"]),
            "offer_economics": {
                "value_if_saved_12m": round(float(business.value_if_saved([m], a)[0]), 0),
                "offer_cost": round(float(business.offer_cost([m], a)[0]), 0),
                "expected_net_value_of_offer": round(float(business.expected_net_value([p], [m], a)[0]), 0),
                "break_even_churn_probability_pct": round(100 * business.break_even_probability(m, a), 1),
                "recommended_to_contact": bool(r["policy_contact"]),
            },
        }

    def simulate(self, discount_pct: float | None = None, offer_months: int | None = None, save_rate: float | None = None,
                 contact_cost: float | None = None, budget: float | None = None, max_customers: int | None = None,
                 only_positive_value: bool = False, **filters) -> dict:
        a = self._assumptions(discount_pct=discount_pct, offer_months=offer_months, save_rate=save_rate,
                              contact_cost=contact_cost)
        target = self.filter_book(**filters).reset_index(drop=True)
        result = business.simulate_campaign(target, a, budget=budget, max_customers=max_customers,
                                            only_positive_value=only_positive_value)
        result["eligible_customers"] = int(len(target))
        result["assumptions_used"] = a.to_dict()
        result["filters"] = {k: v for k, v in filters.items() if v is not None}
        if budget is not None:
            result["budget"] = budget
        return result

    def profit_curve(self, **assumption_overrides) -> list[dict]:
        a = self._assumptions(**assumption_overrides)
        b = self.book
        curve = business.profit_curve(b["churn_probability"].to_numpy(), b["MonthlyCharges"].to_numpy(), a, points=51)
        return curve.round(1).to_dict(orient="records")

    def pilot(self, save_rate: float | None = None, alpha: float = 0.05, power: float = 0.80,
              min_churn_probability: float | None = None) -> dict:
        a = self._assumptions(save_rate=save_rate)
        pool = self.filter_book(min_churn_probability=min_churn_probability if min_churn_probability is not None else HIGH_RISK)
        baseline = float(pool["churn_probability"].mean())
        out = business.pilot_sample_size(baseline, a.save_rate, alpha=alpha, power=power)
        out["eligible_pool"] = int(len(pool))
        out["pool_definition"] = f"customers with churn probability >= {100 * (min_churn_probability if min_churn_probability is not None else HIGH_RISK):.0f}%"
        out["fits_in_pool"] = out["total"] <= len(pool)
        out["assumed_save_rate_pct"] = round(100 * a.save_rate, 1)
        out["design"] = ("Randomly split eligible customers into an offer group and a no-offer holdout; compare "
                         "churn after the offer period. The difference is the true save rate.")
        return out

    def model_card(self) -> dict:
        m = self.metrics
        c = m["selection"]["chosen"]
        t = m["test"][c]
        return {
            "model": m["selection"]["chosen_name"],
            "why_this_model": m["selection"]["reason"],
            "evaluated_on": f"{m['data']['n_test']} held-out customers never used in training",
            "roc_auc": t["roc_auc"],
            "pr_auc": t["pr_auc"],
            "top_decile_lift": t["top_decile_lift"],
            "brier_score": t["brier"],
            "expected_calibration_error": t["ece"],
            "calibration_plain_english": (f"On average, predicted churn probabilities are within {100 * t['ece']:.1f} "
                                          "percentage points of the observed churn rate."),
            "policy_net_value_test": t["policy_net_value"],
            "rule_of_thumb_net_value_test": m["test"]["rule"]["policy_net_value"],
            "model_minus_rule_ci95": m["bootstrap"]["chosen_minus_rule_ci95"],
            "contact_everyone_net_value_test": m["test_contact_everyone_net_value"],
            "top_drivers": [g["feature"] for g in m["global_importance"][:6]],
            "not_used_as_inputs": m["protected_attributes_excluded"],
            "limitations": [
                "Predicts who is likely to leave, not who an offer will change (no uplift data yet).",
                "Save rate is an assumption until a randomized pilot measures it.",
                "Trained on one public dataset snapshot; no drift monitoring yet.",
            ],
        }


@lru_cache(maxsize=1)
def get_service() -> RetentionService:
    return RetentionService.from_artifacts()
