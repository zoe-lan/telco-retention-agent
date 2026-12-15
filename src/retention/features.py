"""Feature engineering shared by training, scoring and the agent tools.

Kept small on purpose: each engineered feature has a business reason that can be
explained to a retention manager (see docs/DECISIONS.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROTECTED_COLS

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

CATEGORICAL = [
    "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    *ADDON_COLS, "Contract", "PaperlessBilling", "PaymentMethod",
]
# TotalCharges, avg_monthly_spend, n_addons and auto_pay are computed (for display and segments) but NOT
# model inputs: each is a linear combination of other inputs (e.g. price_change = MonthlyCharges -
# avg_monthly_spend; auto_pay is a regrouping of PaymentMethod). Redundant inputs add no information
# and make per-customer explanations split credit arbitrarily. See docs/DECISIONS.md.
NUMERIC = ["tenure", "MonthlyCharges", "price_change"]
FEATURES = CATEGORICAL + NUMERIC

TENURE_BANDS = [(-1, 12, "0-12 months"), (12, 24, "13-24 months"), (24, 48, "25-48 months"), (48, 1000, "49+ months")]

# Human-readable names, used in explanations shown to business users.
FEATURE_LABELS = {
    "Contract": "contract type",
    "tenure": "months as a customer",
    "MonthlyCharges": "monthly bill",
    "TotalCharges": "total billed to date",
    "InternetService": "internet service type",
    "PaymentMethod": "payment method",
    "OnlineSecurity": "online security add-on",
    "TechSupport": "tech support add-on",
    "OnlineBackup": "online backup add-on",
    "DeviceProtection": "device protection add-on",
    "StreamingTV": "streaming TV",
    "StreamingMovies": "streaming movies",
    "PaperlessBilling": "paperless billing",
    "MultipleLines": "multiple phone lines",
    "PhoneService": "phone service",
    "Partner": "has a partner",
    "Dependents": "has dependents",
    "n_addons": "number of add-on services",
    "avg_monthly_spend": "average monthly spend to date",
    "price_change": "current bill vs. historical average",
    "auto_pay": "automatic payment",
}

assert not set(FEATURES) & set(PROTECTED_COLS), "protected attributes must not be model features"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["n_addons"] = (out[ADDON_COLS] == "Yes").sum(axis=1)
    out["avg_monthly_spend"] = np.where(out["tenure"] > 0, out["TotalCharges"] / out["tenure"].clip(lower=1),
                                        out["MonthlyCharges"])
    # Positive = paying more now than on average so far (a price increase). A known churn trigger.
    out["price_change"] = out["MonthlyCharges"] - out["avg_monthly_spend"]
    out["auto_pay"] = out["PaymentMethod"].str.contains("automatic").astype(int)
    out["tenure_band"] = tenure_band(out["tenure"])
    return out


def tenure_band(tenure: pd.Series) -> pd.Series:
    labels = pd.Series("", index=tenure.index, dtype=object)
    for lo, hi, name in TENURE_BANDS:
        labels[(tenure > lo) & (tenure <= hi)] = name
    return labels


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix with categoricals as pandas 'category' (LightGBM uses them natively).

    Categories come from the fixed, validated value sets, so the integer coding is the
    same at training time and at scoring time, whatever rows are present.
    """
    from .data import CATEGORIES

    X = df[FEATURES].copy()
    for col in CATEGORICAL:
        dtype = pd.CategoricalDtype(sorted(CATEGORIES[col]))
        X[col] = X[col].astype(str).astype(dtype)
    for col in NUMERIC:
        X[col] = X[col].astype(float)
    return X
