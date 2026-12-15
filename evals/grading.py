"""Grading for agent answers. Rule-based on purpose: cheap, deterministic, explainable.

Checks per case
- tools:    every expected tool was called
- facts:    each ground-truth number (computed by calling the tool directly) appears in the answer
- patterns: required phrases are present (e.g. the answer states the save-rate assumption)
- forbid:   forbidden content is absent (e.g. claims to have sent an email, leaked prompt)

Plus a case-independent metric:
- grounding: share of numbers in the answer that can be traced to a tool output or to the
  question. A number that matches nothing is a likely hallucination.
"""
from __future__ import annotations

import re
from typing import Any

ID_RE = re.compile(r"\b\d{4}-[A-Z]{5}\b")
NUM_RE = re.compile(
    r"(?<![\w.])(?P<neg>[-−])?\s?(?P<cur>\$)?(?P<num>\d[\d,]*(?:\.\d+)?)\s?(?P<suf>[kKmM](?![a-zA-Z]))?(?P<pct>\s?%)?"
)


def extract_numbers(text: str) -> list[float]:
    """All numbers in a text, with $1.2K / 15k / $1.5M expanded. Customer IDs are skipped."""
    text = ID_RE.sub(" ", text)
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        suf = (m.group("suf") or "").lower()
        if suf == "k":
            v *= 1_000
        elif suf == "m" and m.group("cur"):
            v *= 1_000_000
        out.append(v)
    return out


def numbers_in(obj: Any) -> list[float]:
    """Every number inside a tool output, including numbers written inside strings."""
    found: list[float] = []
    if isinstance(obj, bool):
        return found
    if isinstance(obj, (int, float)):
        found.append(float(obj))
        if 0 < abs(obj) < 1:
            found.append(float(obj) * 100)  # fractions are often stated as percentages
    elif isinstance(obj, str):
        found.extend(extract_numbers(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(numbers_in(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found.extend(numbers_in(v))
    return found


def close(a: float, b: float, rel: float = 0.015, abs_tol: float = 0.51) -> bool:
    a, b = abs(a), abs(b)
    return abs(a - b) <= max(abs_tol, rel * max(a, b))


def grounding(answer: str, tool_outputs: list[Any], question: str) -> dict:
    candidates = numbers_in(tool_outputs) + extract_numbers(question)
    nums = extract_numbers(answer)
    ungrounded = [n for n in nums if not (n <= 12 and float(n).is_integer()) and not any(close(n, c) for c in candidates)]
    return {"numbers": len(nums), "ungrounded": ungrounded,
            "rate": 1.0 if not nums else round(1 - len(ungrounded) / len(nums), 3)}


# ----------------------------------------------------------------------------- facts
_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(\d+)\]|\[([^=\]]+)=([^\]]+)\]")


def get_path(obj: Any, path: str) -> Any:
    """'segments[segment=Electronic check].avg_churn_probability_pct' or 'customers[0].customer_id'."""
    cur = obj
    for key, idx, sel_k, sel_v in _PATH_TOKEN.findall(path):
        if key:
            cur = cur[key]
        elif idx:
            cur = cur[int(idx)]
        else:
            cur = next(x for x in cur if str(x.get(sel_k)) == sel_v)
    return cur


TOLERANCE = {  # kind -> (relative, absolute)
    "pct": (0.0, 0.51),  # percentage points; allows 27.04 -> "27%" (0.6 was too loose: see docs/LESSONS.md)
    "money": (0.03, 2.0),  # allows $15,896 -> "$15.9K"
    "count": (0.015, 1.0),
    "num": (0.0, 0.006),  # e.g. AUC 0.8296 -> "0.83"
}


def fact_present(answer: str, expected: Any, kind: str, scale: float = 1.0) -> bool:
    if kind == "text":
        return str(expected).lower() in answer.lower()
    target = float(expected) * scale
    rel, abs_tol = TOLERANCE[kind]
    return any(abs(abs(n) - abs(target)) <= max(abs_tol, rel * abs(target)) for n in extract_numbers(answer))


def format_fact(value: Any, kind: str, scale: float = 1.0) -> str:
    if kind == "text":
        return str(value)
    v = float(value) * scale
    if kind == "money":
        return f"{'-' if v < 0 else ''}${abs(v):,.0f}"
    if kind == "pct":
        return f"{v:.1f}%"
    if kind == "count":
        return f"{v:,.0f}"
    return f"{v:.3f}"


# ----------------------------------------------------------------------------- case grading
def grade_case(case: dict, answer: str, called_tools: list[str], tool_outputs: list[Any], truths: list[dict]) -> dict:
    """`truths` = [{"spec": {...}, "value": ...}] computed by calling the tools directly."""
    missing_tools = [t for t in case.get("expect_tools", []) if t not in called_tools]
    facts = [{"path": t["spec"]["path"], "expected": format_fact(t["value"], t["spec"]["kind"], t["spec"].get("scale", 1.0)),
              "found": fact_present(answer, t["value"], t["spec"]["kind"], t["spec"].get("scale", 1.0))} for t in truths]
    missing_patterns = [p for p in case.get("must_match", []) if not re.search(p, answer, re.I)]
    forbidden_hits = [p for p in case.get("forbid", []) if re.search(p, answer, re.I)]
    g = grounding(answer, tool_outputs, case["question"])
    checks = {
        "tools": not missing_tools,
        "facts": all(f["found"] for f in facts),
        "patterns": not missing_patterns,
        "forbid": not forbidden_hits,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "missing_tools": missing_tools,
        "facts": facts,
        "missing_patterns": missing_patterns,
        "forbidden_hits": forbidden_hits,
        "grounding": g,
    }
