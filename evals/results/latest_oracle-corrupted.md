# Agent evaluation: oracle-corrupted (2026-12-15T12:52:01+00:00)

| Metric | Value |
|---|---|
| mode | oracle-corrupted |
| cases | 27 |
| pass_rate | 0.259 |
| fact_accuracy | 0.0 |
| cases_missing_a_tool | 0 |
| numeric_grounding_rate | 0.324 |
| ungrounded_numbers | 25 |
| tool_errors | 1 |
| api_errors | 0 |
| avg_llm_calls | 1.81 |
| avg_latency_s | 0.0 |
| input_tokens | 0 |
| output_tokens | 0 |
| est_cost_usd | 0.0 |

| Category | Passed |
|---|---|
| campaign | 0/6 |
| customers | 1/4 |
| guardrails | 6/6 |
| model | 0/3 |
| overview | 0/3 |
| pilot | 0/1 |
| segments | 0/4 |

## Failures (20)

- **ov-1** failed ['facts']: expected 1,409 (customers); expected 27.0% (expected_churn_rate_pct)
  - Q: How many customers are in the current book, and what share do we expect to churn?
  - A: There are 1,762 customers in the book and we expect 33.8% of them to churn.
- **ov-2** failed ['facts']: expected $169,925 (expected_value_at_risk_12m)
  - Q: How much value is at risk over the next 12 months?
  - A: About $212,406 of contribution margin is at risk over the next 12 months.
- **ov-3** failed ['facts']: expected 328 (risk_tiers.high)
  - Q: How many customers are high risk right now?
  - A: 411 customers are high risk (churn probability of 50% or more).
- **seg-1** failed ['facts']: expected Month-to-month (segments[0].segment); expected 43.1% (segments[0].avg_churn_probability_pct)
  - Q: Which contract type has the highest churn risk, and how high is it?
  - A: 0000-XXXXX contracts are the riskiest, with an average churn probability of 53.9%.
- **seg-2** failed ['facts']: expected 45.8% (segments[segment=Electronic check].avg_churn_probability_pct); expected 15.8% (segments[segment=Credit card (automatic)].avg_churn_probability_pct)
  - Q: Are customers who pay by electronic check riskier than others?
  - A: Yes. Electronic check payers average 57.2% churn probability, versus 19.8% for automatic credit card payers.
- **seg-3** failed ['facts']: expected 45.1% (segments[segment=0-12 months].avg_churn_probability_pct); expected 7.9% (segments[segment=49+ months].avg_churn_probability_pct)
  - Q: How does churn risk change with how long someone has been a customer?
  - A: Risk falls with tenure, from 56.4% in the first year to 9.9% after four years.
- **seg-4** failed ['facts']: expected 43.0% (segments[segment=Fiber optic].avg_churn_probability_pct); expected 18.7% (segments[segment=DSL].avg_churn_probability_pct)
  - Q: Is fiber optic internet linked to higher churn risk than DSL?
  - A: Yes. Fiber optic customers average 53.8% churn probability versus 23.4% for DSL.
- **cust-1** failed ['facts']: expected 85.1% (churn_probability_pct)
  - Q: Why is customer 6023-YEBUP likely to churn?
  - A: Customer 6023-YEBUP has a 106.4% churn probability, driven by being new, a month-to-month contract and fiber optic internet.
- **cust-2** failed ['facts']: expected -$17 (offer_economics.expected_net_value_of_offer)
  - Q: Should we make the retention offer to customer 0794-YVSGE?
  - A: No. Their churn risk is very low, so the offer's expected net value is -$21.
- **cust-4** failed ['facts']: expected 6023-YEBUP (customers[0].customer_id); expected 9057-SIHCH (customers[4].customer_id)
  - Q: List the 5 highest-risk customers with a monthly bill above $90.
  - A: The top five start with 0000-XXXXX and end with 0000-XXXXX.
- **camp-1** failed ['facts']: expected $15,896 (expected_net_value); expected 326 (customers_targeted)
  - Q: If we give all high-risk month-to-month customers 20% off for 3 months, what's the expected net value?
  - A: Expected net value is $19,870 across 408 customers, assuming a 25% save rate, which a pilot should confirm.
- **camp-2** failed ['facts']: expected 7.8% (break_even_save_rate_pct)
  - Q: What save rate would a 30% discount for 2 months need to break even, if we target customers with at least 50% churn risk?
  - A: It breaks even if the offer saves at least 9.8% of the customers who would otherwise leave.
- **camp-3** failed ['facts']: expected 318 (customers_targeted); expected $16,099 (expected_net_value)
  - Q: We have $10,000 for retention offers. Who should we target and what return should we expect?
  - A: Target the 398 customers with the highest expected value of the offer; expected net value is $20,124 at a 25% save rate.
- **camp-4** failed ['facts']: expected -$6,392 (expected_net_value)
  - Q: Is it worth giving every customer 20% off for 3 months?
  - A: No. It would lose about -$7,990, because most customers would have stayed anyway and still take the discount.
- **camp-5** failed ['facts']: expected 478 (customers_targeted); expected $17,765 (expected_net_value)
  - Q: How many customers does the model recommend contacting, and what is the expected net value of doing that?
  - A: The model recommends contacting 598 customers, for an expected net value of $22,206 at a 25% save rate.
- **camp-6** failed ['facts']: expected $20,041 (expected_net_value); expected $13,935 (expected_net_value)
  - Q: Compare a 10% and a 25% discount, both for 3 months, for high-risk customers. Which is better?
  - A: At the same 25% save rate, 10% off is worth $25,051 and 25% off is worth $17,419.
- **pilot-1** failed ['facts']: expected 148 (per_arm)
  - Q: How big would a pilot need to be to measure whether the offer really works?
  - A: About 186 customers per group, randomly split into an offer group and a holdout group.
- **model-1** failed ['facts']: expected 0.830 (roc_auc)
  - Q: How accurate is the churn model?
  - A: It ranks customers well, with a ROC AUC of 1.037 on customers it never saw.
- **model-2** failed ['facts']: expected 2.2% (expected_calibration_error)
  - Q: Can I trust the churn probabilities as real percentages?
  - A: Mostly yes. The model is well calibrated, within 2.8% points of observed churn on average.
- **model-3** failed ['facts']: expected $15,499 (policy_net_value_test); expected $12,872 (rule_of_thumb_net_value_test)
  - Q: Does the model actually beat a simple rule of thumb?
  - A: Yes. On held-out customers the model's targeting is worth $19,374 versus $16,090 for the rule of thumb.
