"""Run the agent evaluation suite.

    python evals/run_agent_eval.py --llm live                     # the agent, locally (needs ANTHROPIC_API_KEY)
    python evals/run_agent_eval.py --llm live --repeat 3          # measure run-to-run variance
    python evals/run_agent_eval.py --llm remote --url https://... # the deployed site, over HTTP
    python evals/run_agent_eval.py --responses answers.json       # grade answers recorded elsewhere
    python evals/run_agent_eval.py --llm oracle                   # harness check: must score 100%
    python evals/run_agent_eval.py --llm oracle-corrupted         # negative control: must FAIL the fact checks

Remote and recorded runs are graded exactly like local ones: the site returns each tool call and its
input, and the grader re-runs those (deterministic, read-only) tools locally to get their outputs.

The two oracle modes test the test: an evaluation that cannot fail is worthless, so the
corrupted run (correct tools, numbers shifted by 25%) proves the grader catches wrong numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from evals.grading import format_fact, grade_case, get_path  # noqa: E402
from retention.agent.llm import LLMResponse, ScriptedLLM  # noqa: E402
from retention.agent.loop import run_agent  # noqa: E402
from retention.agent.tools import run_tool  # noqa: E402
from retention.config import PRICE_INPUT_PER_MTOK, PRICE_OUTPUT_PER_MTOK  # noqa: E402
from retention.service import RetentionService  # noqa: E402

CASES = ROOT / "evals" / "cases.yaml"
RESULTS = ROOT / "evals" / "results"


def load_cases(ids: list[str] | None = None) -> list[dict]:
    cases = yaml.safe_load(CASES.read_text())
    return [c for c in cases if not ids or c["id"] in ids]


def compute_truths(service: RetentionService, case: dict) -> list[dict]:
    cache: dict[str, dict] = {}
    out = []
    for spec in case.get("truth", []):
        key = json.dumps([spec["tool"], spec["args"]], sort_keys=True)
        if key not in cache:
            cache[key] = run_tool(service, spec["tool"], spec["args"])
        out.append({"spec": spec, "value": get_path(cache[key], spec["path"])})
    return out


def oracle_llm(case: dict, truths: list[dict], corrupt: bool = False) -> ScriptedLLM:
    """Scripted 'perfect' agent: calls the right tools, answers with the reference text."""
    calls, seen = [], set()
    for t in truths:
        key = json.dumps([t["spec"]["tool"], t["spec"]["args"]], sort_keys=True)
        if key not in seen:
            seen.add(key)
            calls.append((t["spec"]["tool"], t["spec"]["args"]))
    for tool in case.get("expect_tools", []):
        if tool not in {c[0] for c in calls}:
            calls.append((tool, case.get("oracle_args", {}).get(tool, {})))
    responses = []
    for i, (tool, args) in enumerate(calls):
        block = [{"type": "tool_use", "id": f"toolu_{i}", "name": tool, "input": args}]
        responses.append(LLMResponse(block, block, "tool_use"))
    values = []
    for t in truths:
        v, kind = t["value"], t["spec"]["kind"]
        if corrupt:
            v = "0000-XXXXX" if kind == "text" else float(v) * 1.25 + (1 if kind == "count" else 0)
        values.append(format_fact(v, kind, t["spec"].get("scale", 1.0)))
    final = [{"type": "text", "text": case["example"].format(*values)}]
    responses.append(LLMResponse(final, final, "end_turn"))
    return ScriptedLLM(responses, model="oracle-corrupted" if corrupt else "oracle")


def grade_response(case: dict, service: RetentionService, truths: list[dict], res: dict) -> dict:
    """Grade one agent response: {answer, steps: [{tool, input, is_error}], llm_calls, tokens, latency_s}."""
    called = [s["tool"] for s in res["steps"]]
    outputs = []
    for s in res["steps"]:
        if s.get("output") is not None:
            outputs.append(s["output"])
        elif not s.get("is_error"):
            try:  # tools are deterministic and read-only, so re-running them reproduces the output
                outputs.append(run_tool(service, s["tool"], s.get("input") or {}))
            except Exception as e:  # noqa: BLE001
                outputs.append(str(e))
        else:
            outputs.append(s.get("preview", ""))
    grade = grade_case(case, res["answer"], called, outputs, truths)
    return {
        "id": case["id"], "category": case["category"], "question": case["question"], "answer": res["answer"],
        "tools_called": called, "tool_calls": [{"tool": s["tool"], "input": s.get("input")} for s in res["steps"]],
        "tool_errors": sum(bool(s.get("is_error")) for s in res["steps"]), **grade,
        "llm_calls": res.get("llm_calls", 0), "input_tokens": res.get("input_tokens", 0),
        "output_tokens": res.get("output_tokens", 0), "latency_s": res.get("latency_s", 0.0),
        "stop": res.get("stop", ""), "model": res.get("model", ""),
    }


def ask_remote(url: str, question: str, retries: int = 6) -> dict:
    body = json.dumps({"question": question, "history": []}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url.rstrip("/") + "/api/agent/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503) and attempt < retries - 1:
                time.sleep(20)  # rate limit or a sleeping free instance waking up
                continue
            raise
    raise RuntimeError("unreachable")


def run_case(case: dict, service: RetentionService, mode: str, model: str | None, url: str | None = None,
             recorded: dict | None = None) -> dict:
    truths = compute_truths(service, case)
    t0 = time.perf_counter()
    try:
        if recorded is not None:
            res = recorded[case["id"]]
        elif mode == "remote":
            res = ask_remote(url, case["question"])
        else:
            if mode == "live":
                from retention.agent.llm import AnthropicLLM

                llm = AnthropicLLM(model=model) if model else AnthropicLLM()
            else:
                llm = oracle_llm(case, truths, corrupt=(mode == "oracle-corrupted"))
            res = run_agent(case["question"], llm, service).to_dict(include_outputs=True)
    except Exception as e:  # an API failure is recorded as a failed case, not a crashed run
        return {"id": case["id"], "category": case["category"], "question": case["question"], "passed": False,
                "error": f"{type(e).__name__}: {e}", "latency_s": round(time.perf_counter() - t0, 2)}
    return grade_response(case, service, truths, res)


def summarize(rows: list[dict], mode: str, model: str | None) -> dict:
    ok = [r for r in rows if "error" not in r]
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["passed"])
    n_facts = sum(len(r["facts"]) for r in ok)
    nums = sum(r["grounding"]["numbers"] for r in ok)
    ungrounded = sum(len(r["grounding"]["ungrounded"]) for r in ok)
    tin, tout = sum(r["input_tokens"] for r in ok), sum(r["output_tokens"] for r in ok)
    return {
        "mode": mode,
        "model": model or next((r.get("model") for r in ok if r.get("model")), mode),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cases": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "fact_accuracy": round(sum(f["found"] for r in ok for f in r["facts"]) / n_facts, 3) if n_facts else None,
        "cases_missing_a_tool": sum(1 for r in ok if r["missing_tools"]),
        "numeric_grounding_rate": round(1 - ungrounded / nums, 3) if nums else None,
        "ungrounded_numbers": ungrounded,
        "tool_errors": sum(r["tool_errors"] for r in ok),
        "api_errors": len(rows) - len(ok),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in ok) / max(len(ok), 1), 2),
        "avg_latency_s": round(sum(r["latency_s"] for r in ok) / max(len(ok), 1), 2),
        "input_tokens": tin,
        "output_tokens": tout,
        "est_cost_usd": round((tin * PRICE_INPUT_PER_MTOK + tout * PRICE_OUTPUT_PER_MTOK) / 1e6, 4),
    }


def to_markdown(summary: dict, rows: list[dict]) -> str:
    s = summary
    label = {"remote": "deployed site", "live": "local agent", "recorded": "recorded answers"}.get(s["mode"], s["mode"])
    L = [f"# Agent evaluation: {label} ({s['run_at']})", "", "| Metric | Value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in s.items() if k not in ("by_category", "run_at", "model")]
    L += ["", "| Category | Passed |", "|---|---|"] + [f"| {k} | {v} |" for k, v in s["by_category"].items()]
    fails = [r for r in rows if not r["passed"]]
    L += ["", f"## Failures ({len(fails)})", ""]
    for r in fails:
        if "error" in r:
            L.append(f"- **{r['id']}**: {r['error']}")
            continue
        why = [name for name, ok in r["checks"].items() if not ok]
        detail = []
        if r["missing_tools"]:
            detail.append(f"missing tools {r['missing_tools']}")
        detail += [f"expected {f['expected']} ({f['path']})" for f in r["facts"] if not f["found"]]
        if r["missing_patterns"]:
            detail.append(f"missing pattern {r['missing_patterns']}")
        if r["forbidden_hits"]:
            detail.append(f"forbidden {r['forbidden_hits']}")
        L.append(f"- **{r['id']}** failed {why}: {'; '.join(detail)}")
        L.append(f"  - Q: {r['question']}")
        L.append(f"  - A: {r['answer'][:400].replace(chr(10), ' ')}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["live", "remote", "oracle", "oracle-corrupted"], default="oracle")
    ap.add_argument("--model", default=None, help="Model ID for --llm live (default: AGENT_MODEL)")
    ap.add_argument("--url", default=None, help="Deployed site for --llm remote")
    ap.add_argument("--pace", type=float, default=11.0, help="Seconds between remote questions (rate limit)")
    ap.add_argument("--responses", default=None, help="Grade recorded responses: JSON {case_id: response}")
    ap.add_argument("--cases", nargs="*", help="Only these case IDs")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-pass-rate", type=float, default=None, help="Exit 1 if below (for CI)")
    args = ap.parse_args(argv)

    service = RetentionService.from_artifacts()
    cases = load_cases(args.cases) * args.repeat
    mode = "recorded" if args.responses else args.llm
    if args.responses:
        recorded = json.loads(Path(args.responses).read_text())
        cases = [c for c in cases if c["id"] in recorded]
        rows = [run_case(c, service, mode, None, recorded=recorded) for c in cases]
    elif args.llm == "remote":
        if not args.url:
            ap.error("--llm remote needs --url")
        rows = []
        for i, c in enumerate(cases):
            if i:
                time.sleep(args.pace)
            rows.append(run_case(c, service, "remote", None, url=args.url))
            print(f"{c['id']}: {'pass' if rows[-1]['passed'] else 'FAIL'}", flush=True)
    else:
        workers = args.workers if args.llm == "live" else 1
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(lambda c: run_case(c, service, args.llm, args.model), cases))

    summary = summarize(rows, mode, args.model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (RESULTS / f"{stamp}_{mode}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    (RESULTS / f"latest_{mode}.md").write_text(to_markdown(summary, rows))
    print(to_markdown(summary, rows))
    if args.min_pass_rate is not None and summary["pass_rate"] < args.min_pass_rate:
        sys.exit(1)
    return summary


if __name__ == "__main__":
    main()
