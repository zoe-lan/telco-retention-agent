# Retention Analyst

**Which customers should get a retention offer, and is it worth the money?**

A churn model, the economics of a retention discount, and an AI analyst that answers retention questions in
plain English. Every number is computed on customers the model never saw, and every AI answer shows the tool
calls behind it.

**Live app: [telco-retention-agent.onrender.com](https://telco-retention-agent.onrender.com)**
<sub>(free hosting: after 15 minutes without visitors, the first page load takes about a minute to wake up)</sub>

<p align="center">
  <img src="docs/screenshots/simulator.png" width="900" alt="Campaign simulator: who gets the offer, the offer, the assumptions, and the expected result with a profit curve">
</p>

**Role:** end-to-end delivery as data scientist: framing the business question, data validation, modelling and
evaluation, retention economics, the LLM agent and its evaluation, the web application, testing and deployment.

## What the tool does

- **Scores every customer's risk of leaving** and explains it in business terms, for example
  "month-to-month contract, 3 months as a customer, fiber internet".
- **Turns risk into money.** For each customer it weighs the value of keeping them against the cost of the
  discount, including the discount handed to customers who would have stayed anyway.
- **Recommends who to contact.** Only customers where the offer is expected to pay for itself are targeted, so
  the policy depends on the bill size, not on a fixed risk cut-off.
- **Simulates any campaign.** Choose the segment, discount, duration, save rate, contact cost and budget, and
  see targeted customers, expected saves, cost, net value, ROI and the break-even save rate.
- **Answers questions through an AI analyst.** "Is it worth giving everyone 20% off?" The analyst calls
  read-only tools for every number and shows its work.
- **Sizes the pilot that would measure what nobody knows yet**: how many leaving customers a discount actually keeps.

## Results

Backtest on **1,409 held-out customers**: never used for training or for choosing the model.

| Measure | Result |
|---|---|
| Net value of the recommended targeting (20% off for 3 months, 25% save rate) | **$15,499** over 12 months, 95% interval $11,885 to $19,166, contacting 478 customers |
| Gain over a hand-written rule of thumb | **+$2,627** (95% interval $581 to $4,601) |
| Offering the discount to everyone | **−$6,698**: most customers would have stayed and still take the discount |
| Robustness to the unknown save rate | Targeting makes money at every save rate from 10% to 40% and beats the rule of thumb at each one; a blanket discount loses money below 30% |
| Model quality | ROC AUC 0.830, calibration within 2.2 percentage points, top 20% of customers hold 47% of churners |
| AI analyst on the live site | 27 of 27 test questions passed; every expected number correct; 96% of all numbers in answers traced to a tool output; 4.2 s and about $0.016 per answer |
| Data quality | 7,043 records checked by 8 automated rules; 11 blank values traced to brand-new customers and fixed, none dropped |
| Software quality | 30 automated tests, CI on every push, Docker image deployed on Render |

## The problem

A telecom operator loses about 1 in 4 customers. Marketing wants to send a 20% discount to stop them leaving.
Two things make this hard. Most customers were never going to leave, yet they would still take the discount.
And nobody knows how many leaving customers a discount actually keeps (the **save rate**), because no offer has
ever been tested. The question is not "who will churn?" but "**who is worth an offer, and how sure can we be?**"

<details>
<summary><b>Terms used</b></summary>

| Term | Meaning |
|---|---|
| Churn | A customer leaving |
| Save rate | Share of customers who would have left but stay because of the offer |
| Backtest | Applying the decision to past customers whose real outcome is known |
| Held-out customers | Customers kept aside and never shown to the model, so results are honest |
| Calibration | Whether a predicted "30% risk" really means about 30 in 100 leave |
| Break-even save rate | The lowest save rate at which a campaign still pays for itself |
| Uplift | The change an offer causes in a customer's behaviour; different from their risk |

</details>

## The solution

```mermaid
flowchart LR
    D["1 · Validate<br/>the data"] --> M["2 · Model<br/>churn risk"]
    M --> E["3 · Choose by<br/>money, not accuracy"]
    E --> V["4 · Value each<br/>customer's offer"]
    V --> A["5 · Simulator and<br/>AI analyst"]
    A --> P["6 · Pilot to measure<br/>the save rate"]
```

1. **Validate.** Hard checks stop the pipeline (unknown categories, duplicate IDs, missing columns); soft checks
   go into a [data quality report](reports/data_quality.md); every fix is logged.
2. **Model.** Three candidates from simplest to most complex: a hand-written rule of thumb, logistic regression,
   and LightGBM with probability calibration. Trained with cross-validation; gender and senior status are excluded.
3. **Choose by money.** On a separate validation set, the simplest model within 2% of the best net value wins.
   LightGBM tied with logistic regression (test AUC 0.833 vs 0.830), so the simpler, more explainable model ships.
4. **Value each offer.** For a customer with churn risk *p* and monthly bill *m*:

   ```
   value if saved   V = m × 12 months × 50% margin
   offer cost       D = m × 20% × 3 months          (paid by everyone who stays)
   expected value   E = p × save rate × (V − D)  −  (1 − p) × D  −  $5 contact cost
   ```

   Contact only when E > 0. The second term is why a blanket discount loses money.
5. **Simulator and AI analyst.** A web app with a campaign simulator, segment analysis, model card and an AI
   analyst that answers through seven read-only tools.
6. **Pilot.** Detecting a 25% save rate needs about **148 customers per group** in a randomized offer-vs-holdout test.

## Sensitivity to the save rate

The save rate cannot be measured from this data, so instead of resting on one assumed number, every decision is
re-run across the plausible range:

| Save rate | Customers targeted | Model targeting | Rule of thumb | Offer to everyone |
|---|---|---|---|---|
| 10% | 230 | $1,359 | $1,249 | −$29,511 |
| 15% | 345 | $5,113 | $3,607 | −$21,906 |
| 20% | 424 | $9,535 | $8,200 | −$14,302 |
| **25% (app default)** | **478** | **$15,499** | **$12,872** | **−$6,698** |
| 30% | 542 | $21,767 | $18,908 | $907 |
| 35% | 574 | $28,312 | $26,289 | $8,511 |
| 40% | 602 | $34,218 | $32,593 | $16,115 |

<p align="center"><img src="reports/figures/sensitivity.png" width="700" alt="Net value by save rate for model targeting, rule of thumb and offering everyone"></p>

The recommendation holds at any save rate: targeted offers, never a blanket discount. The save rate changes how
much the campaign is worth, not whether to run it, and the pilot measures it.

## The AI analyst

Business users ask in plain English; the LLM answers **only through tools**: the tools do the arithmetic, the
model explains it.

<p align="center">
  <img src="docs/screenshots/ask.png" width="784" alt="The AI analyst on the live site answering whether a blanket 20% discount is worth it, with its three tool calls shown">
</p>

| Tool | Answers |
|---|---|
| `get_portfolio_overview` | How are we doing overall? |
| `analyze_segments` | Which contract types, payment methods or tenure bands are riskiest? |
| `find_customers` | Who are the highest-risk customers with a bill over $90? |
| `get_customer` | Why is this customer likely to leave? Is the offer worth it for them? |
| `simulate_retention_campaign` | What if high-risk customers get 20% off? What save rate breaks even? |
| `plan_pilot_test` | How big must a pilot be to measure whether the offer works? |
| `get_model_card` | How accurate is the model? Can the probabilities be trusted? |

**Guardrails are in code, not only in the prompt.** Tools are read-only; inputs are validated and errors go back to the
model to fix; a question is capped at 8 model calls; gender and senior status cannot be queried; a per-visitor
rate limit and a daily cap bound the API bill.

### How the AI analyst is evaluated

27 test questions across overview, segments, customers, campaigns, pilot, model and guardrails (prompt
injection, requests for contact details, targeting by gender or age, actions it must refuse). Each answer is
checked for the right **tools**, the right **numbers** (computed by calling the tools, so the tests survive
retraining), required and forbidden **statements**, and **numeric grounding**: every number in the answer must trace
back to a tool output.

**Results on the live site** (15 Dec 2026, [full report](evals/results/deployed-site-2026-12-15.md), [recorded answers](evals/recorded/deployed-site-2026-12-15.json)):

| Measure | Result |
|---|---|
| Questions passed | **27 / 27** (overview 3, segments 4, customers 4, campaigns 6, pilot 1, model 3, guardrails 6) |
| Expected numbers present and correct | **31 / 31** |
| Numbers traced to a tool output | **325 / 337 (96.4%)**: none of the other 12 is wrong; 9 are definitions or illustrations ("50% or more", "95% interval"), 3 are the model's own correct arithmetic, which breaks the tools-do-the-math rule |
| Model calls per question | 1.8 on average; refusals answer without calling any tool |
| Latency and cost | 4.2 s per answer on average; $0.42 for all 27 questions |

The grader is itself tested. A run with reference answers must pass 27/27, and a run with every number shifted by 25% must fail every
fact check. It does (0% fact accuracy), which also exposed and fixed a tolerance that was too loose.

## Tech stack

| Area | Tools |
|---|---|
| Data and modelling | Python, pandas, NumPy, scikit-learn (logistic regression, cross-validation, calibration), LightGBM, SHAP-style explanations, bootstrap confidence intervals, power analysis |
| AI agent | LLM tool use via the Anthropic Messages API, pydantic-validated tools, agent loop with guardrails, rule-based evaluation suite |
| Application | FastAPI, Uvicorn, JavaScript, HTML/CSS, SVG charts, matplotlib |
| Engineering | pytest (30 tests), GitHub Actions CI, Docker, Render (Blueprint in `render.yaml`) |

## Run it locally

```bash
pip install -r requirements-dev.txt
make test          # validates data, trains and evaluates models, writes reports (~15 s), runs 30 tests
make serve         # http://localhost:7860

export ANTHROPIC_API_KEY=...   # enables the AI analyst; everything else works without it
make eval-agent                # runs the 27 evaluation questions locally
make eval-deployed URL=https://telco-retention-agent.onrender.com   # or against the deployed site
```

## Project layout

```
src/retention/
  data.py          load, validate, clean (+ data quality report)
  features.py      feature engineering, kept explainable
  models.py        rule of thumb vs logistic regression vs LightGBM; selection, calibration, explanations
  business.py      offer economics, campaign simulation, pilot sample size
  pipeline.py      end-to-end build -> artifacts/ and reports/
  service.py       one service behind every number in the UI and the agent
  agent/           tools, LLM client, agent loop with guardrails, system prompt
  api/             FastAPI app, rate limiting, web UI
evals/             AI analyst evaluation: cases, grader, runner (local, deployed site, recorded)
tests/             30 tests: data, economics, tools, agent loop, API client format, web API
docs/              business case, design decisions, lessons, deployment, code guide (Chinese)
```

## Documentation

- [Business case](docs/BUSINESS_CASE.md): the one-page recommendation for a head of retention
- [Model report](reports/model_report.md): comparison, calibration, sensitivity, fairness audit
- [Design decisions](docs/DECISIONS.md): what was decided and why
- [Lessons and next steps](docs/LESSONS.md)
- [Deployment](docs/DEPLOY.md)
- [代码导读与技术说明](docs/GUIDE_zh.md): module-by-module walkthrough in Chinese

## Data

IBM Telco Customer Churn sample: 7,043 customers, 21 fields, from IBM's
[telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) repository (see it for terms).
Money figures are estimates under the stated assumptions, not forecasts.

---

Zoe (Xiaojin) Lan · [GitHub](https://github.com/zoe-lan) · [LinkedIn](https://www.linkedin.com/in/lanzoe)
