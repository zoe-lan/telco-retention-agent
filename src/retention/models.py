"""Train, compare, calibrate and explain the churn models.

Three candidates, from simplest to most complex:
  1. rule      - the heuristic a retention team would write by hand (points system)
  2. logistic  - one-hot logistic regression
  3. lightgbm  - gradient-boosted trees, calibrated with Platt scaling

Discipline: models are tuned with cross-validation on TRAIN, compared on VALID, and the
chosen model is reported once on TEST. The test customers also become the "current
customer book" the app and the agent work with, so every score shown is out-of-sample.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import business
from .config import RANDOM_STATE, TARGET, BusinessAssumptions
from .features import CATEGORICAL, FEATURE_LABELS, NUMERIC, model_matrix


# --------------------------------------------------------------------------- split
def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60 / 20 / 20 split into train, valid, test."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=RANDOM_STATE)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=RANDOM_STATE)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------- models
class RuleBaseline(ClassifierMixin, BaseEstimator):
    """Hand-written retention heuristic, turned into a probability by the churn rate of each score."""

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return (
            2 * (X["Contract"].astype(str) == "Month-to-month").to_numpy()
            + (X["tenure"] <= 12).to_numpy()
            + (X["InternetService"].astype(str) == "Fiber optic").to_numpy()
            + (X["PaymentMethod"].astype(str) == "Electronic check").to_numpy()
        ).astype(int)

    def fit(self, X, y):
        s, y = self._score(X), np.asarray(y)
        # Laplace-smoothed churn rate per score level.
        self.rate_ = {int(k): (y[s == k].sum() + 1) / ((s == k).sum() + 2) for k in range(6)}
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.array([self.rate_[int(k)] for k in self._score(X)])
        return np.column_stack([1 - p, p])


def make_logistic() -> GridSearchCV:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])
    return GridSearchCV(pipe, {"clf__C": [0.1, 1.0]}, scoring="roc_auc",
                        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=2)


def make_lightgbm() -> GridSearchCV:
    base = LGBMClassifier(
        learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=1, verbose=-1,
    )
    grid = {"num_leaves": [7, 15], "min_child_samples": [20, 60], "n_estimators": [250, 500]}
    return GridSearchCV(base, grid, scoring="roc_auc",
                        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=2)


def train_all(train: pd.DataFrame) -> dict:
    X, y = model_matrix(train), train[TARGET].to_numpy()
    rule = RuleBaseline().fit(X, y)

    logit = make_logistic().fit(X, y)
    # Background mean of the transformed training matrix, for linear SHAP explanations.
    logit.best_estimator_.background_mean_ = np.asarray(
        logit.best_estimator_.named_steps["pre"].transform(X).mean(axis=0)).ravel()

    lgb_search = make_lightgbm().fit(X, y)
    # Platt scaling fitted on out-of-fold predictions; ensemble=False keeps ONE tree model,
    # so explanations come from exactly the model that scores customers.
    lgbm = CalibratedClassifierCV(
        LGBMClassifier(**lgb_search.best_estimator_.get_params()), method="sigmoid",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), ensemble=False,
    ).fit(X, y)

    return {
        "models": {"rule": rule, "logistic": logit.best_estimator_, "lightgbm": lgbm},
        "cv": {
            "logistic": {"best_params": logit.best_params_, "cv_roc_auc": round(logit.best_score_, 4)},
            "lightgbm": {"best_params": lgb_search.best_params_, "cv_roc_auc": round(lgb_search.best_score_, 4)},
        },
    }


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(model_matrix(df))[:, 1]


# --------------------------------------------------------------------------- metrics
def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(pd.Series(p), bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"p": p, "y": y, "bin": q}).groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True)


def gains(y: np.ndarray, p: np.ndarray, points: int = 101) -> pd.DataFrame:
    order = np.argsort(-p, kind="stable")
    cum = np.concatenate([[0], np.cumsum(y[order])])
    n = len(y)
    ks = np.unique(np.round(np.linspace(0, n, points)).astype(int))
    return pd.DataFrame({"pct_contacted": 100 * ks / n, "pct_churners_captured": 100 * cum[ks] / y.sum()})


def evaluate(y: np.ndarray, p: np.ndarray, monthly: np.ndarray, a: BusinessAssumptions) -> dict:
    n = len(y)
    order = np.argsort(-p, kind="stable")
    top10 = order[: max(1, n // 10)]
    top20 = order[: max(1, n // 5)]
    policy = business.expected_net_value(p, monthly, a) > 0
    realized = business.realized_net_value(y, monthly, a)
    curve = business.profit_curve(p, monthly, a, y=y)
    best = curve.loc[curve["net_value"].idxmax()]
    tp = int((policy & (y == 1)).sum())
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "log_loss": round(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "top_decile_lift": round(y[top10].mean() / y.mean(), 2),
        "churners_captured_top20_pct": round(100 * y[top20].sum() / y.sum(), 1),
        "policy_contacted": int(policy.sum()),
        "policy_precision": round(tp / max(int(policy.sum()), 1), 3),
        "policy_recall": round(tp / max(int(y.sum()), 1), 3),
        "policy_net_value": round(float(realized[policy].sum()), 0),
        "best_topk_pct": float(best["pct_contacted"]),
        "best_topk_net_value": round(float(best["net_value"]), 0),
    }


# --------------------------------------------------------------------------- selection
COMPLEXITY = ["rule", "logistic", "lightgbm"]  # simplest first
NAMES_FOR_REPORT = {"rule": "Rule of thumb", "logistic": "Logistic regression", "lightgbm": "LightGBM (calibrated)"}


def select_model(valid_metrics: dict[str, dict], tolerance: float = 0.02) -> tuple[str, str]:
    """Pick the SIMPLEST model whose validation net value is within `tolerance` of the best.

    Business value decides, not AUC: a model only earns extra complexity if it earns money.
    """
    best = max(m["policy_net_value"] for m in valid_metrics.values())
    for name in COMPLEXITY:
        v = valid_metrics[name]["policy_net_value"]
        if v >= best * (1 - tolerance):
            reason = (f"{NAMES_FOR_REPORT[name]} is the simplest model whose validation net value is within "
                      f"{tolerance:.0%} of the best (${v:,.0f} vs ${best:,.0f}); extra complexity has to earn money.")
            return name, reason
    raise RuntimeError("unreachable")


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = RANDOM_STATE) -> tuple[float, float]:
    """95% percentile interval for the SUM of per-customer values (customers resampled)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    sums = values[rng.integers(0, n, size=(n_boot, n))].sum(axis=1)
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


# --------------------------------------------------------------------------- explanations
def contributions(model, df: pd.DataFrame) -> pd.DataFrame:
    """Per-customer feature contributions to churn risk, in log-odds, one column per feature.

    - LightGBM: TreeSHAP from the booster (exact for trees).
    - Logistic regression: linear SHAP, coef * (x - training mean), one-hot columns summed
      back to their original feature.
    """
    X = model_matrix(df)
    if isinstance(model, CalibratedClassifierCV):
        base = model.calibrated_classifiers_[0].estimator
        contrib = base.booster_.predict(X, pred_contrib=True)
        return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=df.index)
    if isinstance(model, Pipeline):
        pre, clf = model.named_steps["pre"], model.named_steps["clf"]
        Z = np.asarray(pre.transform(X))
        phi = clf.coef_.ravel() * (Z - model.background_mean_)
        names = pre.get_feature_names_out()
        out = pd.DataFrame(0.0, index=df.index, columns=X.columns)
        for j, name in enumerate(names):
            kind, rest = name.split("__", 1)
            if kind == "num":
                col = rest
            else:
                col = max((c for c in CATEGORICAL if rest.startswith(c + "_")), key=len)
            out[col] += phi[:, j]
        return out
    raise TypeError(f"No explanation method for {type(model).__name__}")


def _fmt_value(col: str, v) -> str:
    if col in ("MonthlyCharges", "TotalCharges", "avg_monthly_spend"):
        return f"${float(v):,.2f}"
    if col == "price_change":
        return f"{'+' if float(v) >= 0 else '-'}${abs(float(v)):,.2f}/month"
    if col == "tenure":
        return f"{int(v)} month{'s' if int(v) != 1 else ''}"
    if col == "auto_pay":
        return "yes" if int(v) else "no"
    if col == "n_addons":
        return str(int(v))
    return str(v)


def top_drivers(contrib_row: pd.Series, data_row: pd.Series, k: int = 3) -> list[dict]:
    """The k features pushing this customer's churn risk up the most (and down, if few push up)."""
    s = contrib_row.sort_values(ascending=False)
    out = []
    for col, val in s.items():
        if len(out) >= k:
            break
        if val <= 0.02:  # ignore features that barely move the score
            break
        out.append({"feature": FEATURE_LABELS.get(col, col), "value": _fmt_value(col, data_row[col]),
                    "effect": "raises risk", "strength": round(float(val), 3)})
    protective = contrib_row.sort_values().head(2)
    for col, val in protective.items():
        if val < -0.02:
            out.append({"feature": FEATURE_LABELS.get(col, col), "value": _fmt_value(col, data_row[col]),
                        "effect": "lowers risk", "strength": round(float(val), 3)})
    return out


def global_importance(contrib: pd.DataFrame, k: int = 12) -> list[dict]:
    imp = contrib.abs().mean().sort_values(ascending=False).head(k)
    return [{"feature": FEATURE_LABELS.get(c, c), "column": c, "mean_abs_shap": round(float(v), 4)} for c, v in imp.items()]


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
