# Business case: targeted retention offers

**For:** Head of Customer Retention · **Decision needed:** approve a 3-month randomized pilot

## The question

About 1 in 4 customers in our data churned. Marketing has proposed a 20% discount for 3 months to stop them leaving.
**Who should get it, and will it pay for itself?**

## What we found

Analysis of a book of **1,409 customers** (a 20% sample of the base, scored by a churn model that never saw them):

1. **We expect 27% of these customers to leave, putting about $170K of 12-month margin at risk.**
2. **The risk is concentrated.** Month-to-month customers are 56% of the book but hold 88% of the value at risk
   ($150K of $170K). Risk is also highest in the first year (45% average churn probability), on fiber internet (43%)
   and for customers paying by electronic check (46%).
3. **A discount for everyone loses money:** an expected **−$6.4K** on this book. Three in four customers would have
   stayed anyway, and they would take the discount too.
4. **A targeted offer makes money.** Offer it only where the expected value is positive: 478 customers (34%).
   - Expected net value: **$17.8K** on this book (cost $15.2K, about 69 customers kept).
   - In a backtest against what customers actually did: **$15.5K** (95% range $11.9K to $19.2K).
   - That beats a hand-written targeting rule by **$2.6K** (95% range $0.6K to $4.6K).
5. **The plan survives a much weaker offer.** It breaks even if the offer keeps just **10%** of the customers who would
   otherwise leave (we assumed 25%). Re-run across save rates from 10% to 40%, targeted offers make money at every
   level, while a blanket discount loses money at any save rate below 30%:

   | Save rate | Targeted customers | Targeted offer (backtest) | Discount for everyone (backtest) |
   |---|---|---|---|
   | 10% | 230 | $1,359 | −$29,511 |
   | 15% | 345 | $5,113 | −$21,906 |
   | 20% | 424 | $9,535 | −$14,302 |
   | 25% | 478 | $15,499 | −$6,698 |
   | 30% | 542 | $21,767 | $907 |
   | 40% | 602 | $34,218 | $16,115 |

## What we don't know (and why it matters)

- **The save rate is an assumption.** Nobody knows yet what share of leaving customers a discount actually keeps:
  no customer in this data was ever made an offer. The 25% used in the app is a planning value; the table above
  shows that the recommendation does not depend on it, only the size of the payoff does.
- **Likely to leave ≠ persuadable.** The model finds who is at risk, not who the offer will change.
- **Discount depth.** If a 10% discount kept as many customers as 20%, it would be worth about $25K instead of
  $18K. We don't know whether it does, and only a test can tell us.

## Recommendation

1. **Do not run a blanket discount.**
2. **Run a randomized pilot first.** Take high-risk customers (churn probability ≥ 50%), randomly assign them to a
   **20% offer, a 10% offer, or no offer**, and compare churn after the offer period.
   - Detecting a 25% save rate needs about **148 customers per group** (95% confidence, 80% power).
   - Three groups need about 450 customers. The full customer base has roughly five times this book's 328 high-risk
     customers, so that fits easily; the demo book alone fits two groups.
3. **Then scale** the winning offer with expected-value targeting, using the measured save rate.
4. **Look beyond discounts.** Moving month-to-month customers to annual contracts and onboarding them to auto-pay
   are worth testing. The data shows these groups churn less, but that is correlation; a test would show whether moving customers into them causes lower churn.

## Risks and safeguards

| Risk | Safeguard |
|---|---|
| Offer trains customers to threaten to leave | Offers are proactive and targeted; the pilot measures long-term effect |
| Unfair treatment of groups | Gender and senior status are not model inputs; a fairness audit shows contact rates track actual churn in each group |
| Model goes stale | Retrain and recheck calibration quarterly; the pipeline rebuilds in seconds |
| Over-trusting AI answers | The AI analyst shows every tool call; its numbers are checked against the tools in 27 test questions |

## Assumptions

12-month horizon · 50% contribution margin · 25% save rate · 20% discount for 3 months · $5 to contact a customer.
All of them can be changed in the app's campaign simulator.
