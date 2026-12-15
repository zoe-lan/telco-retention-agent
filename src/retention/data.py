"""Load, clean and validate the raw Telco churn export.

Validation is split into hard checks (stop the pipeline: the data cannot be trusted)
and soft checks (record in the data quality report: the data is usable but a human
should know). Every fix applied to the data is logged so the report can explain it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_RAW, ID_COL, TARGET

CATEGORIES: dict[str, set[str]] = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    "Churn": {"Yes", "No"},
}


class DataValidationError(ValueError):
    """Raised when a hard data check fails."""


@dataclass
class QualityReport:
    n_rows_raw: int = 0
    n_rows_clean: int = 0
    hard_checks: list[dict] = field(default_factory=list)
    soft_checks: list[dict] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def add(self, kind: str, name: str, passed: bool, detail: str) -> None:
        bucket = self.hard_checks if kind == "hard" else self.soft_checks
        bucket.append({"check": name, "passed": bool(passed), "detail": detail})

    def to_markdown(self) -> str:
        lines = ["# Data quality report", ""]
        lines.append(f"Rows in raw file: **{self.n_rows_raw:,}** · rows after cleaning: **{self.n_rows_clean:,}**")
        lines.append("")
        for title, rows in (("Hard checks (pipeline stops if any fail)", self.hard_checks),
                            ("Soft checks (recorded, reviewed by a human)", self.soft_checks)):
            lines += [f"## {title}", "", "| Check | Result | Detail |", "|---|---|---|"]
            for r in rows:
                lines.append(f"| {r['check']} | {'pass' if r['passed'] else '**FLAG**'} | {r['detail']} |")
            lines.append("")
        lines += ["## Fixes applied", ""] + [f"- {f}" for f in self.fixes] + [""]
        lines += ["## Summary", ""] + [f"- **{k}**: {v}" for k, v in self.summary.items()] + [""]
        return "\n".join(lines)


def load_raw(path: Path = DATA_RAW) -> pd.DataFrame:
    # Read everything as text first: the export stores blanks in a numeric column.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
    rep = QualityReport(n_rows_raw=len(raw))
    df = raw.copy()

    # ---------- hard checks ----------
    expected_cols = {ID_COL, "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", *CATEGORIES}
    missing_cols = sorted(expected_cols - set(df.columns))
    rep.add("hard", "All expected columns present", not missing_cols,
            "none missing" if not missing_cols else f"missing: {missing_cols}")

    dup = int(df[ID_COL].duplicated().sum()) if ID_COL in df else -1
    rep.add("hard", "customerID is unique", dup == 0, f"{dup} duplicate IDs")

    bad_cats = {}
    for col, allowed in CATEGORIES.items():
        if col in df:
            extra = set(df[col].unique()) - allowed
            if extra:
                bad_cats[col] = sorted(extra)
    rep.add("hard", "Categorical values in the known set", not bad_cats,
            "all known" if not bad_cats else f"unexpected: {bad_cats}")

    if any(not c["passed"] for c in rep.hard_checks):
        raise DataValidationError(rep.to_markdown())

    # ---------- type conversion and fixes ----------
    for col in ("tenure", "MonthlyCharges", "SeniorCitizen"):
        df[col] = pd.to_numeric(df[col], errors="raise")

    blank_total = df["TotalCharges"].str.strip() == ""
    n_blank = int(blank_total.sum())
    blank_tenures = sorted(df.loc[blank_total, "tenure"].unique().tolist())
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].where(~blank_total, np.nan))
    if n_blank:
        # All blanks belong to customers with tenure 0: they have not been billed yet.
        df.loc[blank_total, "TotalCharges"] = 0.0
        rep.fixes.append(
            f"TotalCharges was blank for {n_blank} customers, all with tenure {blank_tenures}. "
            "They joined this month and have not been billed, so the value is set to 0 (not dropped)."
        )
    rep.add("soft", "Blank TotalCharges only for brand-new customers", blank_tenures in ([], [0]),
            f"{n_blank} blanks, tenure values {blank_tenures}")

    # ---------- range and consistency checks ----------
    rep.add("soft", "tenure within 0-72 months", df["tenure"].between(0, 72).all(),
            f"min {df['tenure'].min()}, max {df['tenure'].max()}")
    rep.add("soft", "MonthlyCharges positive", (df["MonthlyCharges"] > 0).all(),
            f"min {df['MonthlyCharges'].min():.2f}, max {df['MonthlyCharges'].max():.2f}")

    billed = df["tenure"] > 0
    implied = df.loc[billed, "TotalCharges"] / (df.loc[billed, "tenure"] * df.loc[billed, "MonthlyCharges"])
    off = int(((implied < 0.7) | (implied > 1.3)).sum())
    rep.add("soft", "TotalCharges close to tenure x MonthlyCharges (within 30%)", off / max(billed.sum(), 1) < 0.05,
            f"{off} customers ({off / billed.sum():.1%}) outside the band; median ratio {implied.median():.2f}. "
            "Differences are expected when prices change, which is why price_change is a feature.")

    no_internet = df["InternetService"] == "No"
    addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    inconsistent = int((no_internet & (df.loc[:, addon_cols] != "No internet service").any(axis=1)).sum())
    rep.add("soft", "Internet add-ons consistent with InternetService", inconsistent == 0,
            f"{inconsistent} customers with add-ons but no internet")

    # ---------- target ----------
    df[TARGET] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["Churn"])
    rep.n_rows_clean = len(df)
    rep.summary = {
        "Customers": f"{len(df):,}",
        "Churn rate": f"{df[TARGET].mean():.1%}",
        "Median tenure (months)": f"{df['tenure'].median():.0f}",
        "Median monthly charge": f"${df['MonthlyCharges'].median():.2f}",
        "Month-to-month share": f"{(df['Contract'] == 'Month-to-month').mean():.1%}",
    }
    return df, rep
