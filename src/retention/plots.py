"""Static report figures (PNG, light mode).

Style rules: one axis per chart, 2px lines, recessive hairline grid, text in text
colors (never series colors), a legend plus direct end labels for <= 4 series, and
reference lines dashed in the secondary text color with their name on them.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
SERIES = {"rule": "#257de0", "logistic": "#f47230", "lightgbm": "#00b894"}
NAMES = {"rule": "Rule of thumb", "logistic": "Logistic regression", "lightgbm": "LightGBM (calibrated)"}


def _style(ax, title: str, subtitle: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=26)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=TEXT_2, fontsize=9, va="bottom")


def _legend(ax, keys: list[str], loc: str = "lower right") -> None:
    handles = [plt.Line2D([0], [0], color=SERIES[k], lw=2) for k in keys]
    leg = ax.legend(handles, [NAMES[k] for k in keys], frameon=False, fontsize=9, loc=loc)
    for t in leg.get_texts():
        t.set_color(TEXT)


def _ref_line_label(ax, x, y, text, **kw) -> None:
    ax.text(x, y, text, color=TEXT_2, fontsize=8.5, **kw)


def gains_chart(curves: dict[str, pd.DataFrame], chosen: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ax.plot([0, 100], [0, 100], color=TEXT_2, lw=1.5, ls=(0, (6, 4)))
    _ref_line_label(ax, 64, 61, "Random targeting", va="top")
    for k, c in curves.items():
        ax.plot(c["pct_contacted"], c["pct_churners_captured"], color=SERIES[k], lw=2, solid_capstyle="round")
    # Direct label: the story is the 20% mark.
    lg = curves[chosen]
    y20 = float(lg.loc[(lg["pct_contacted"] - 20).abs().idxmin(), "pct_churners_captured"])
    ax.scatter([20], [y20], s=64, color=SERIES[chosen], edgecolor=SURFACE, linewidth=2, zorder=5)
    ax.annotate(f"Top 20% of customers\nhold {y20:.0f}% of churners", (20, y20), xytext=(2, 82),
                color=TEXT, fontsize=9, va="center", arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    _style(ax, "Who to call first: cumulative gains on held-out customers",
           "Share of all churners reached when contacting the riskiest customers first", "% of customers contacted",
           "% of churners reached")
    _legend(ax, list(curves))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def calibration_chart(tables: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=150)
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1.5, ls=(0, (6, 4)))
    _ref_line_label(ax, 0.79, 0.84, "Perfect calibration", ha="right")
    for k, t in tables.items():
        ax.plot(t["predicted"], t["observed"], color=SERIES[k], lw=2)
        ax.scatter(t["predicted"], t["observed"], s=56, color=SERIES[k], edgecolor=SURFACE, linewidth=2, zorder=5)
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    _style(ax, "Can the probabilities be read as percentages?",
           "Predicted vs. observed churn, 10 equal-size groups of held-out customers",
           "Predicted churn probability", "Observed churn rate")
    _legend(ax, list(tables))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def profit_chart(curves: dict[str, pd.DataFrame], policy_point: tuple[float, float], chosen: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ax.axhline(0, color=TEXT_2, lw=1.5, ls=(0, (6, 4)))
    _ref_line_label(ax, 101, 0, " Break-even", va="center")
    for k, c in curves.items():
        ax.plot(c["pct_contacted"], c["net_value"] / 1000, color=SERIES[k], lw=2)
    x, y = policy_point
    ax.scatter([x], [y / 1000], s=64, color=SERIES[chosen], edgecolor=SURFACE, linewidth=2, zorder=5)
    top = max(float(c["net_value"].max()) for c in curves.values()) / 1000
    ax.annotate(f"Model policy: contact {x:.0f}%, net ${y / 1000:,.1f}K", (x, y / 1000), xytext=(x + 10, top * 1.14),
                color=TEXT, fontsize=9, va="center", arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=1))
    ax.set_xlim(0, 100)
    ax.set_ylim(top=top * 1.25)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{'-' if v < 0 else ''}${abs(v):,.0f}K"))
    _style(ax, "How many customers to offer the discount to",
           "Net value over 12 months on held-out customers, by share contacted (default assumptions)",
           "% of customers contacted (highest risk first)", "Net value")
    _legend(ax, list(curves), loc="lower left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def importance_chart(importance: list[dict], model_name: str, path: Path) -> None:
    items = list(reversed(importance))
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    vals = [i["mean_abs_shap"] for i in items]
    bars = ax.barh([i["feature"] for i in items], vals, height=0.55, color=SERIES["rule"])
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + max(vals) * 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center",
                color=TEXT, fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.grid(axis="y", visible=False)
    _style(ax, "What drives churn risk", f"Mean absolute SHAP value (log-odds), {NAMES[model_name]}, held-out customers",
           "Average impact on churn risk", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def sensitivity_chart(rows: list[dict], chosen: str, path: Path) -> None:
    x = [r["save_rate_pct"] for r in rows]
    series = {
        chosen: [r["model_backtest_net_value"] / 1000 for r in rows],
        "rule": [r["rule_backtest_net_value"] / 1000 for r in rows],
        "everyone": [r["everyone_backtest_net_value"] / 1000 for r in rows],
    }
    colors = {chosen: SERIES[chosen], "rule": SERIES["rule"], "everyone": SERIES["lightgbm"]}
    names = {chosen: NAMES[chosen] + " policy", "rule": "Rule of thumb", "everyone": "Offer to everyone"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ax.plot([x[0] - 1.5, x[-1] + 1], [0, 0], color=TEXT_2, lw=1.5, ls=(0, (6, 4)))
    ax.text(x[-1] + 1.3, 0, "Break-even", color=TEXT_2, fontsize=8.5, va="center")
    for k, ys in series.items():
        ax.plot(x, ys, color=colors[k], lw=2)
        ax.scatter(x, ys, s=36, color=colors[k], edgecolor=SURFACE, linewidth=2, zorder=5)
    i = x.index(25)
    ax.annotate("Assumed in the app (25%)", (25, series[chosen][i]), xytext=(24, series[chosen][i] + 6.5),
                ha="right", color=TEXT, fontsize=9, arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=1))
    handles = [plt.Line2D([0], [0], color=colors[k], lw=2) for k in series]
    leg = ax.legend(handles, [names[k] for k in series], frameon=False, fontsize=9, loc="lower right")
    for t in leg.get_texts():
        t.set_color(TEXT)
    ax.set_xticks(x)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{'-' if v < 0 else ''}${abs(v):,.0f}K"))
    ax.set_xlim(x[0] - 1.5, x[-1] + 6)
    _style(ax, "The decision holds across save rates",
           "Backtest net value on held-out customers if the offer keeps this share of would-be churners",
           "Save rate (unknown until a pilot measures it)", "Net value, 12 months")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
