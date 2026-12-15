# Design decisions

Each entry records the decision, the alternatives, and the reason. Most of them came down to one question: does this make the
answer more trustworthy for the person acting on it?

## Data

**Blank `TotalCharges` set to 0, not dropped.** All 11 blanks belong to customers with 0 months of tenure. They joined
this month and have not been billed. Dropping them would remove exactly the newest customers, who are the riskiest group.

**Hard vs. soft checks.** Unknown categories, duplicate IDs and missing columns stop the pipeline, because the data
can't be trusted. Range and consistency issues are recorded in the data quality report for a human to review.

## Features

**Few features, each with a business reason.** The one engineered model input is `price_change` (current bill minus
the average bill so far), a known churn trigger.

**Redundant inputs removed.** `TotalCharges`, average spend, number of add-ons and auto-pay were first model
inputs, but each is a combination of other inputs (e.g. `price_change = MonthlyCharges − avg spend`). They added no
accuracy, and they made per-customer explanations split credit in confusing ways ("total billed to date *lowers*
risk"). The app still computes them for display.

**Gender and senior status excluded.** Offers are a pricing decision. Protected attributes are not model inputs and
no tool can filter by them. Because other features can still act as proxies, the model report includes a fairness
audit of who the policy would contact.

## Modelling and evaluation

**Three candidates, from simplest to most complex.** These are a hand-written rule of thumb (what the team would do
without a model), logistic regression, and LightGBM. The rule is the baseline the model has to beat.

**Train / validation / test, used once each.** Hyperparameters are tuned by 5-fold CV on train. The model is chosen
on validation. Results are reported once on test, and the test customers become the app's customer book, so every
score shown is out-of-sample.

**Chosen on money, not AUC.** The selection metric is the net value of the targeting policy on validation. Rule:
pick the simplest model within 2% of the best. LightGBM was best on validation ($16,786 vs $16,590 for logistic),
but within 2%, so logistic regression ships. It is easier to explain, easier to audit, and within noise of LightGBM on test (AUC 0.830 vs 0.833;
net value $15,499 vs $15,851, both inside the bootstrap interval).

**Calibration checked, because probabilities feed money math.** A ranking metric like AUC is not enough when
`p × value` drives decisions. Expected calibration error is reported, LightGBM is Platt-scaled, and logistic
regression is already well calibrated (2.2 points).

**Uncertainty reported.** A bootstrap over customers gives 95% intervals for policy value and for the gain over the
rule of thumb. A $2.6K gain could be noise; its interval ($0.6K to $4.6K) says it probably isn't.

**Expected-value policy, not a fixed threshold.** The break-even churn probability depends on the bill: a $100/month
customer is worth contacting at a lower risk than a $20/month one. So the policy is "contact if E > 0", not "contact if p > 0.5".

## Agent

**Tools compute, the model explains.** LLMs are unreliable at arithmetic and tempted to fill gaps. Every number comes
from a deterministic tool, and the system prompt forbids any figure not returned by one. The eval's grounding check verifies this.

**One `RetentionService` behind both the UI and the agent.** The dashboard and the analyst can never disagree.

**Read-only by design.** No tool can send, change or delete anything. "Send this customer an offer" is out of reach in
code, whatever the prompt says.

**Guardrails in code.** Validated tool inputs (errors go back to the model as `is_error`), a cap of 8 model calls,
input length limits, chat history restricted to text turns, raw tool outputs kept out of the browser, and a per-visitor
rate limit plus a global daily cap so a public demo can't run up an unbounded bill. The per-visitor limit keys on the
forwarded IP, which a determined user can spoof; the daily cap is the real cost bound.

**Model and effort configurable.** The default is a mid-size model at `medium` effort, a balance of answer
quality, latency and cost for a chat UI. Both can be overridden with environment variables (e.g. Haiku for cost).

## The save rate

**Treated as unknown, not invented.** The dataset records who left, but no customer was ever offered a discount, so
the share of leavers a discount keeps cannot be estimated from it. Rather than present one made-up number as fact,
the app uses 25% as a planning value, the report re-runs every decision from 10% to 40%, and the business case
recommends the randomized pilot that would measure it. The recommendation is the same at every save rate.

## Evaluation of the agent

**Evaluated where it runs.** The same 27 cases run against the local agent or against the deployed site over HTTP.
The site returns each tool call and its input, and the grader re-runs those deterministic tools to get the outputs, so
deployed answers are graded exactly like local ones.

**Rule-based grading.** It is cheap, deterministic, and every failure has a readable reason. An LLM judge can be
added later for tone and helpfulness, but facts are checked by rules.

**Ground truth computed, not written down.** Cases name a tool, arguments and a field. The runner calls the tool to get
the expected value, so retraining the model doesn't silently break the eval.

**Negative control.** The `oracle-corrupted` run gives the right tool calls with numbers shifted by 25%. It must fail the fact
checks. That is how we know the grader can catch a wrong answer.

## Shipping

**One container, deployed from code.** The model is trained during the Docker build: it is reproducible, and there are no binary
artifacts in git. The image serves the API and the static UI on `$PORT`. `render.yaml` describes the Render
service (free plan, Singapore region, health check, secret API key), so the deployment itself is versioned.

**Vanilla JS front end.** There is no build step and nothing to maintain. The UI is a thin layer over the API, which is the real product.
