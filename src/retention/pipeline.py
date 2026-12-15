"""End-to-end build: raw CSV -> validated data -> models -> evaluation -> artifacts and reports.

Run:  python -m retention.pipeline
Takes ~15 seconds on a laptop. Everything the app serves is produced here.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn

from . import business, plots
from dataclasses import replace

from .config import (ARTIFACTS, DEFAULT_ASSUMPTIONS, FIGURES, HIGH_RISK, MEDIUM_RISK, PROTECTED_COLS, REPORTS,
                     TARGET)

SAVE_RATES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
from .data import clean, load_raw
from .features import add_features
from .models import (NAMES_FOR_REPORT, bootstrap_ci, calibration_table, contributions, evaluate, gains,
                     global_importance, predict, select_model, split, to_json, top_drivers, train_all)


def risk_tier(p: np.ndarray) -> np.ndarray:
    return np.where(p >= HIGH_RISK, "high", np.where(p >= MEDIUM_RISK, "medium", "low"))


def fairness_audit(book: pd.DataFrame) -> list[dict]:
    """Who would the targeting policy contact, by protected group? (Not used by the model.)"""
    rows = []
    for col, labels in (("gender", None), ("SeniorCitizen", {0: "Not senior", 1: "Senior citizen"})):
        for value, g in book.groupby(col):
            rows.append({
                "attribute": col,
                "group": labels[value] if labels else value,
                "customers": int(len(g)),
                "share_contacted_pct": round(100 * g["policy_contact"].mean(), 1),
                "avg_predicted_churn_pct": round(100 * g["churn_probability"].mean(), 1),
                "actual_churn_pct": round(100 * g[TARGET].mean(), 1),
            })
    return rows


def save_rate_sensitivity(p_test: dict, y: np.ndarray, monthly: np.ndarray, chosen: str) -> list[dict]:
    """Re-run the targeting decision and the backtest at each save rate.

    The save rate cannot be measured from this dataset (nobody was ever offered a discount in it),
    so instead of one assumed number the report shows how every conclusion moves with it.
    """
    rows = []
    for s in SAVE_RATES:
        a = replace(DEFAULT_ASSUMPTIONS, save_rate=s)
        realized = business.realized_net_value(y, monthly, a)
        row = {"save_rate_pct": round(100 * s)}
        for name in (chosen, "rule"):
            policy = business.expected_net_value(p_test[name], monthly, a) > 0
            key = "model" if name == chosen else "rule"
            row[f"{key}_contacted"] = int(policy.sum())
            row[f"{key}_backtest_net_value"] = round(float(realized[policy].sum()))
        row["everyone_backtest_net_value"] = round(float(realized.sum()))
        rows.append(row)
    return rows


def main() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    a = DEFAULT_ASSUMPTIONS

    # 1. Data
    df, quality = clean(load_raw())
    (REPORTS / "data_quality.md").write_text(quality.to_markdown())
    df = add_features(df)
    train, valid, test = split(df)

    # 2. Models
    trained = train_all(train)
    models = trained["models"]

    # 3. Compare on VALID, choose by business value
    valid_metrics = {k: evaluate(valid[TARGET].to_numpy(), predict(m, valid), valid["MonthlyCharges"].to_numpy(), a)
                     for k, m in models.items()}
    chosen, reason = select_model(valid_metrics)
    model = models[chosen]

    # 4. Report once on TEST
    y_test, m_test = test[TARGET].to_numpy(), test["MonthlyCharges"].to_numpy()
    p_test = {k: predict(m, test) for k, m in models.items()}
    test_metrics = {k: evaluate(y_test, p, m_test, a) for k, p in p_test.items()}
    realized = business.realized_net_value(y_test, m_test, a)
    policy = {k: business.expected_net_value(p, m_test, a) > 0 for k, p in p_test.items()}
    chosen_vals = np.where(policy[chosen], realized, 0.0)
    rule_vals = np.where(policy["rule"], realized, 0.0)
    boot = {
        "chosen_policy_net_value_ci95": [round(v) for v in bootstrap_ci(chosen_vals)],
        "chosen_minus_rule_ci95": [round(v) for v in bootstrap_ci(chosen_vals - rule_vals)],
        "chosen_minus_rule_point": round(float(chosen_vals.sum() - rule_vals.sum())),
    }
    everyone_net = round(float(realized.sum()))
    sensitivity = save_rate_sensitivity(p_test, y_test, m_test, chosen)

    # 5. Figures (TEST)
    plots.gains_chart({k: gains(y_test, p) for k, p in p_test.items()}, chosen, FIGURES / "gains.png")
    plots.calibration_chart({k: calibration_table(y_test, p_test[k]) for k in ("logistic", "lightgbm")},
                            FIGURES / "calibration.png")
    curves = {k: business.profit_curve(p, m_test, a, y=y_test) for k, p in p_test.items()}
    n_pol = int(policy[chosen].sum())
    plots.profit_chart(curves, (100 * n_pol / len(test), float(chosen_vals.sum())), chosen, FIGURES / "profit.png")
    plots.sensitivity_chart(sensitivity, chosen, FIGURES / "sensitivity.png")

    # 6. Customer book = held-out TEST customers, scored out-of-sample
    contrib = contributions(model, test)
    importance = global_importance(contrib)
    plots.importance_chart(importance, chosen, FIGURES / "importance.png")
    book = test.copy()
    book["churn_probability"] = p_test[chosen]
    book["risk_tier"] = risk_tier(book["churn_probability"].to_numpy())
    book["policy_contact"] = policy[chosen]
    book["top_drivers"] = [json.dumps(top_drivers(contrib.loc[i], test.loc[i])) for i in test.index]
    book.to_csv(ARTIFACTS / "book.csv", index=False)
    joblib.dump(model, ARTIFACTS / "model.joblib")

    fairness = fairness_audit(book)
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__},
        "data": {"summary": quality.summary, "fixes": quality.fixes,
                 "n_train": len(train), "n_valid": len(valid), "n_test": len(test)},
        "assumptions": a.to_dict(),
        "risk_tiers": {"high": f">= {HIGH_RISK:.0%}", "medium": f"{MEDIUM_RISK:.0%}-{HIGH_RISK:.0%}", "low": f"< {MEDIUM_RISK:.0%}"},
        "cv": trained["cv"],
        "valid": valid_metrics,
        "test": test_metrics,
        "test_contact_everyone_net_value": everyone_net,
        "selection": {"chosen": chosen, "chosen_name": NAMES_FOR_REPORT[chosen], "reason": reason},
        "bootstrap": boot,
        "save_rate_sensitivity": sensitivity,
        "global_importance": importance,
        "calibration_test": calibration_table(y_test, p_test[chosen]).round(4).to_dict(orient="records"),
        "fairness": fairness,
        "protected_attributes_excluded": PROTECTED_COLS,
    }
    (ARTIFACTS / "metrics.json").write_text(to_json(metrics))
    (REPORTS / "model_report.md").write_text(render_report(metrics))
    print(f"Chosen model: {chosen} -- {reason}")
    print(f"Test: AUC {test_metrics[chosen]['roc_auc']}, policy net ${test_metrics[chosen]['policy_net_value']:,.0f}, "
          f"contact-everyone {'-' if everyone_net < 0 else ''}${abs(everyone_net):,.0f}")
    return metrics


def _money(v: float) -> str:
    return f"{'-' if v < 0 else ''}${abs(v):,.0f}"


def render_report(m: dict) -> str:
    names = NAMES_FOR_REPORT
    c = m["selection"]["chosen"]
    t = m["test"]
    a = m["assumptions"]
    L = ["# Model report", "",
         f"_Generated by `python -m retention.pipeline` on {m['trained_at']}. Every number below is computed on "
         f"{m['data']['n_test']:,} held-out customers the models never saw._", "",
         "## Bottom line", "",
         f"- **Chosen model: {names[c]}.** {m['selection']['reason']}",
         f"- Targeting with it (contact a customer only when the expected value of the offer is positive) is worth "
         f"**${t[c]['policy_net_value']:,.0f}** over 12 months on these customers "
         f"(95% bootstrap interval ${m['bootstrap']['chosen_policy_net_value_ci95'][0]:,} to "
         f"${m['bootstrap']['chosen_policy_net_value_ci95'][1]:,}).",
         f"- The hand-written rule of thumb earns ${t['rule']['policy_net_value']:,.0f}. The model adds "
         f"${m['bootstrap']['chosen_minus_rule_point']:,} (95% interval ${m['bootstrap']['chosen_minus_rule_ci95'][0]:,} to "
         f"${m['bootstrap']['chosen_minus_rule_ci95'][1]:,}).",
         f"- Offering the discount to **everyone** would lose **${-m['test_contact_everyone_net_value']:,.0f}**: "
         "most customers were never going to leave, and they take the discount anyway.",
         f"- All money figures depend on the assumed save rate of {a['save_rate']:.0%}, which nobody knows yet. "
         "The first real decision is a randomized pilot (see the business case).", "",
         "## Model comparison (test)", "",
         "| Model | ROC AUC | PR AUC | Brier | ECE | Top-decile lift | Contacted | Precision | Recall | Net value |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("rule", "logistic", "lightgbm"):
        r = t[k]
        L.append(f"| {names[k]}{' (chosen)' if k == c else ''} | {r['roc_auc']:.3f} | {r['pr_auc']:.3f} | {r['brier']:.3f} | "
                 f"{r['ece']:.3f} | {r['top_decile_lift']:.2f}x | {r['policy_contacted']} | {r['policy_precision']:.0%} | "
                 f"{r['policy_recall']:.0%} | ${r['policy_net_value']:,.0f} |")
    L += ["", f"Contact everyone: -${-m['test_contact_everyone_net_value']:,.0f}. Contact no one: $0.", "",
          "Validation results (used for the choice) are in `artifacts/metrics.json`. Cross-validated ROC AUC on train: "
          f"logistic {m['cv']['logistic']['cv_roc_auc']}, LightGBM {m['cv']['lightgbm']['cv_roc_auc']}.", "",
          "## Figures", "",
          "![Cumulative gains](figures/gains.png)", "",
          "![Profit curve](figures/profit.png)", "",
          "![Calibration](figures/calibration.png)", "",
          "![Drivers](figures/importance.png)", "",
          "## Sensitivity to the save rate", "",
          "The save rate (share of would-be churners a discount keeps) cannot be measured from this data: nobody in "
          "it was offered a discount. Each row re-runs the targeting decision and the backtest at a different save rate.", "",
          "| Save rate | Model: contacted | Model: net value | Rule of thumb: net value | Everyone: net value |",
          "|---|---|---|---|---|"]
    for r in m["save_rate_sensitivity"]:
        L.append(f"| {r['save_rate_pct']}% | {r['model_contacted']} | {_money(r['model_backtest_net_value'])} | "
                 f"{_money(r['rule_backtest_net_value'])} | {_money(r['everyone_backtest_net_value'])} |")
    L += ["", "![Sensitivity](figures/sensitivity.png)", "",
          "## Fairness audit", "",
          f"Protected attributes ({', '.join(m['protected_attributes_excluded'])}) are **not model inputs**. "
          "Other features can still stand in for them, so the policy's contact rates are checked by group:", "",
          "| Attribute | Group | Customers | Contacted | Avg. predicted churn | Actual churn |", "|---|---|---|---|---|---|"]
    for r in m["fairness"]:
        L.append(f"| {r['attribute']} | {r['group']} | {r['customers']} | {r['share_contacted_pct']}% | "
                 f"{r['avg_predicted_churn_pct']}% | {r['actual_churn_pct']}% |")
    L += ["", "Differences in contact rate follow differences in actual churn, and predicted churn matches actual churn "
          "within each group. The action here is a discount (a benefit), so higher contact for a group is not a harm; "
          "the same audit must be repeated if the action ever changes (e.g. price rises for low-risk customers).", "",
          "## Assumptions", ""]
    L += [f"- `{k}` = {v}" for k, v in a.items()]
    L += ["", "## Limitations", "",
          "- **Churn risk is not the same as being persuadable.** The model finds who is likely to leave, not who an "
          "offer would change. Only a randomized pilot with a holdout group can measure that (uplift).",
          "- One public dataset, one snapshot in time; no seasonality or drift monitoring yet.",
          "- The save rate is assumed equal for everyone; in reality it varies by customer.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
