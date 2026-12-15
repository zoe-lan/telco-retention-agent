# Lessons, and what I would do differently

## What surprised me

**The algorithm mattered least.** The hand-written rule of thumb captured about 83% of the model's value
($12.9K vs $15.5K). LightGBM and logistic regression tied. Most of the value came from the decision policy: costing
the discount given to loyal customers, and contacting only where the expected value is positive. Everyone-gets-a-discount
was the real enemy, not a weak model.

**My eval had a bug that only a negative control could find.** The first version accepted a percentage within 0.6
points of the truth. The corrupted run (all numbers shifted 25%) still passed one fact: a 2.2% calibration error
reported as 2.8%. A small value plus a loose absolute tolerance meant a 25% error went unnoticed. I tightened it to the
rounding limit (0.51 points). Without the negative control, I would never have known.

**Clean features beat more features for explanations.** With redundant inputs, the logistic model told one new
customer that their "total billed to date lowers risk". That is mathematically true for the model and useless for
a retention manager. Removing the linearly redundant inputs cost almost no accuracy and made the explanations make sense.

## What I would do differently with more time or data

1. **Measure uplift, not just risk.** Churn risk is not persuadability. Once a pilot has run, the treatment and holdout
   data allow an uplift model (e.g. a T-learner) that targets customers the offer actually changes.
2. **Let the save rate vary.** One save rate for everyone is a simplification; it probably depends on tenure,
   bill size and discount depth.
3. **Use time.** This dataset is one snapshot. With monthly data, I'd validate out-of-time (train on earlier months,
   test on later ones), which is closer to how the model is actually used.
4. **Richer signals.** Support tickets, usage drops, and payment failures usually predict churn better than contract
   fields do.
5. **Monitoring.** Track drift in inputs and calibration over time, and alert when predicted and actual churn diverge.
6. **Agent eval breadth.** Add multi-turn cases ("and what if we made it 10%?"), repeat runs to measure variance
   (pass^k), and an LLM judge for clarity and tone on top of the rule-based fact checks.
7. **Agent cost and latency.** Prompt caching for the system prompt and tool definitions, and streaming responses in the UI.

## Things I'm glad I did early

- Putting every number behind one service, so the UI, the agent and the eval can't drift apart.
- Writing the economics down as a formula before building the model. It decided the selection metric.
- Making the agent read-only, so the riskiest failure modes are impossible, not just discouraged.
