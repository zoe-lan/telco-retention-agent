# Data quality report

Rows in raw file: **7,043** · rows after cleaning: **7,043**

## Hard checks (pipeline stops if any fail)

| Check | Result | Detail |
|---|---|---|
| All expected columns present | pass | none missing |
| customerID is unique | pass | 0 duplicate IDs |
| Categorical values in the known set | pass | all known |

## Soft checks (recorded, reviewed by a human)

| Check | Result | Detail |
|---|---|---|
| Blank TotalCharges only for brand-new customers | pass | 11 blanks, tenure values [0] |
| tenure within 0-72 months | pass | min 0, max 72 |
| MonthlyCharges positive | pass | min 18.25, max 118.75 |
| TotalCharges close to tenure x MonthlyCharges (within 30%) | pass | 13 customers (0.2%) outside the band; median ratio 1.00. Differences are expected when prices change, which is why price_change is a feature. |
| Internet add-ons consistent with InternetService | pass | 0 customers with add-ons but no internet |

## Fixes applied

- TotalCharges was blank for 11 customers, all with tenure [0]. They joined this month and have not been billed, so the value is set to 0 (not dropped).

## Summary

- **Customers**: 7,043
- **Churn rate**: 26.5%
- **Median tenure (months)**: 29
- **Median monthly charge**: $70.35
- **Month-to-month share**: 55.0%
