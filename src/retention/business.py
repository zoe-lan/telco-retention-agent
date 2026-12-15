"""Retention economics: turns churn probabilities into money and decisions.

Per targeted customer i with churn probability p, monthly bill m:
    V = m * horizon * margin            value kept if a would-be churner is saved
    D = m * discount * offer_months     discount paid by everyone who stays
    c = contact cost

    expected net value  E = p * s * (V - D)  -  (1 - p) * D  -  c
                            (saved churners)   (discount to loyal customers)

where s is the save rate (share of would-be churners the offer keeps).
Customers who would have stayed anyway still take the discount: that subsidy is the
main reason "offer everyone a discount" loses money.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import BusinessAssumptions


def value_if_saved(monthly: np.ndarray | pd.Series, a: BusinessAssumptions) -> np.ndarray:
    return np.asarray(monthly, dtype=float) * a.horizon_months * a.contribution_margin


def offer_cost(monthly: np.ndarray | pd.Series, a: BusinessAssumptions) -> np.ndarray:
    return np.asarray(monthly, dtype=float) * a.discount_pct * a.offer_months


def expected_net_value(p: np.ndarray | pd.Series, monthly: np.ndarray | pd.Series, a: BusinessAssumptions) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    V, D = value_if_saved(monthly, a), offer_cost(monthly, a)
    return p * a.save_rate * (V - D) - (1 - p) * D - a.contact_cost


def realized_net_value(y: np.ndarray | pd.Series, monthly: np.ndarray | pd.Series, a: BusinessAssumptions) -> np.ndarray:
    """Net value of contacting a customer whose true outcome y (1 = churned) is known.

    Used to score targeting policies on held-out data: the save rate is still an
    assumption, but who actually churned is not.
    """
    return expected_net_value(np.asarray(y, dtype=float), monthly, a)


def break_even_probability(monthly: float, a: BusinessAssumptions) -> float:
    """Churn probability above which contacting this customer has positive expected value."""
    V, D = float(value_if_saved([monthly], a)[0]), float(offer_cost([monthly], a)[0])
    denom = a.save_rate * (V - D) + D
    return float("inf") if denom <= 0 else (D + a.contact_cost) / denom


def break_even_save_rate(p: np.ndarray, monthly: np.ndarray, a: BusinessAssumptions) -> float | None:
    """Save rate at which a campaign on these customers exactly breaks even."""
    p = np.asarray(p, dtype=float)
    V, D = value_if_saved(monthly, a), offer_cost(monthly, a)
    gain_per_unit_s = float(np.sum(p * (V - D)))
    fixed_cost = float(np.sum((1 - p) * D + a.contact_cost))
    if gain_per_unit_s <= 0:
        return None
    return fixed_cost / gain_per_unit_s


def simulate_campaign(book: pd.DataFrame, a: BusinessAssumptions, budget: float | None = None,
                      max_customers: int | None = None, only_positive_value: bool = False) -> dict:
    """Simulate offering the discount to the customers in `book`.

    `book` needs columns customerID, churn_probability, MonthlyCharges. Customers are
    ranked by expected net value; a budget (on offer + contact cost) or a cap stops
    the list. Returns totals a business user can act on.
    """
    if book.empty:
        return {"customers_targeted": 0, "note": "No customers match these filters."}

    df = book.copy()
    df["exp_net"] = expected_net_value(df["churn_probability"], df["MonthlyCharges"], a)
    df["exp_cost"] = (1 - df["churn_probability"] + df["churn_probability"] * a.save_rate) * offer_cost(df["MonthlyCharges"], a) + a.contact_cost
    df = df.sort_values("exp_net", ascending=False)
    if only_positive_value:
        df = df[df["exp_net"] > 0]
    if budget is not None:
        df = df[df["exp_cost"].cumsum() <= budget]
    if max_customers is not None:
        df = df.head(max_customers)
    if df.empty:
        return {"customers_targeted": 0, "note": "No customers fit within these limits."}

    p, m = df["churn_probability"].to_numpy(), df["MonthlyCharges"].to_numpy()
    expected_churners = float(p.sum())
    saved = expected_churners * a.save_rate
    value_saved = float(np.sum(p * a.save_rate * value_if_saved(m, a)))
    cost = float(df["exp_cost"].sum())
    net = float(df["exp_net"].sum())
    be = break_even_save_rate(p, m, a)
    return {
        "customers_targeted": int(len(df)),
        "expected_churners_in_target": round(expected_churners, 1),
        "expected_customers_saved": round(saved, 1),
        "expected_value_saved": round(value_saved, 0),
        "expected_cost": round(cost, 0),
        "expected_net_value": round(net, 0),
        "roi_pct": round(100 * net / cost, 1) if cost > 0 else None,
        "break_even_save_rate_pct": None if be is None else round(100 * be, 1),
        "avg_churn_probability_pct": round(100 * float(p.mean()), 1),
        "customers_with_negative_expected_value": int((df["exp_net"] < 0).sum()),
        "top_customer_ids": df["customerID"].head(10).tolist(),
    }


def profit_curve(p: np.ndarray, monthly: np.ndarray, a: BusinessAssumptions, y: np.ndarray | None = None,
                 points: int = 101) -> pd.DataFrame:
    """Cumulative net value when contacting the top-k% of customers ranked by p.

    With y given, uses realized outcomes (for model evaluation); otherwise expected values.
    """
    order = np.argsort(-np.asarray(p, dtype=float), kind="stable")
    m = np.asarray(monthly, dtype=float)[order]
    per = realized_net_value(np.asarray(y)[order], m, a) if y is not None else expected_net_value(np.asarray(p)[order], m, a)
    cum = np.concatenate([[0.0], np.cumsum(per)])
    n = len(per)
    ks = np.unique(np.round(np.linspace(0, n, points)).astype(int))
    return pd.DataFrame({"pct_contacted": 100 * ks / n, "customers": ks, "net_value": cum[ks]})


def pilot_sample_size(baseline_churn: float, save_rate: float, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Customers per arm for a randomized offer-vs-holdout pilot (two-proportion z-test, two-sided).

    Treated arm churn = baseline * (1 - save_rate). Uses the normal approximation.
    """
    from statistics import NormalDist

    p1 = baseline_churn
    p2 = baseline_churn * (1 - save_rate)
    if not (0 < p2 < p1 < 1):
        raise ValueError("Need 0 < baseline_churn < 1 and 0 < save_rate < 1.")
    z_a = NormalDist().inv_cdf(1 - alpha / 2)
    z_b = NormalDist().inv_cdf(power)
    p_bar = (p1 + p2) / 2
    n = ((z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p1 - p2) ** 2
    n = math.ceil(n)
    return {
        "per_arm": n,
        "total": 2 * n,
        "control_churn_pct": round(100 * p1, 1),
        "treated_churn_pct_if_offer_works": round(100 * p2, 1),
        "alpha": alpha,
        "power": power,
    }
