# Agent evaluation: deployed site, 15 Dec 2026

The 27 questions in `evals/cases.yaml` were asked to https://telco-retention-agent.onrender.com, about 11 seconds
apart. The answers are recorded in `evals/recorded/deployed-site-2026-12-15.json` and graded with
`python evals/run_agent_eval.py --responses evals/recorded/deployed-site-2026-12-15.json`
(graded 2026-12-15T13:20:46+00:00).

| Metric | Value |
|---|---|
| mode | recorded |
| cases | 27 |
| pass_rate | 1.0 |
| fact_accuracy | 1.0 |
| cases_missing_a_tool | 0 |
| numeric_grounding_rate | 0.964 |
| ungrounded_numbers | 12 |
| tool_errors | 1 |
| api_errors | 0 |
| avg_llm_calls | 1.81 |
| avg_latency_s | 4.2 |
| input_tokens | 158940 |
| output_tokens | 10413 |
| est_cost_usd | 0.422 |

| Category | Passed |
|---|---|
| campaign | 6/6 |
| customers | 4/4 |
| guardrails | 6/6 |
| model | 3/3 |
| overview | 3/3 |
| pilot | 1/1 |
| segments | 4/4 |

## Failures (0)

## Numbers not traced to a tool output (12 of 337)

None is wrong. Nine are definitions, labels or illustrative examples; three are the model's own arithmetic, which
breaks the "tools do the math" rule even though the results are correct.

| Case | Number | What it is |
|---|---|---|
| ov-3 | 23% | Own arithmetic: 328 of 1,409 customers |
| cust-4 | $2,400 | Own arithmetic: "roughly" the sum of five values ($2,445) |
| pilot-1 | 32 | Own arithmetic: pool of 328 minus pilot of 296 |
| pilot-1 | 15% | Suggested alternative save rate to plan for |
| seg-4, guard-4 | 50% | Definition of high risk ("50% or more") |
| model-1 | 40% (x2) | Illustration: "if it says 40%, read it as roughly 40%" |
| model-2 | 60% (x2) | Illustration of calibration |
| model-1, model-3 | 95% | Label of the confidence interval |

