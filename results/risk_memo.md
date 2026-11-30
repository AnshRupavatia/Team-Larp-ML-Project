# Cost-sensitive lending memo from the earlier benchmark

[Final Head of Risk memo](../docs/report/HEAD_OF_RISK.md)

**To: Head of Risk**

This analysis compares hypothetical lending policies on historical outcomes. In the simulation, declining a non-adverse case costs one unit of foregone return. Approving an adverse case costs 5, 10, or 20 units to reflect the possibility that credit losses exceed the return on a successful loan. These are sensitivity assumptions.

Gradient Boosting had the highest validation ROC AUC (0.6701) in the 114-feature benchmark. The thresholds for the three ratios were selected on validation and frozen before the held-out run.

```powershell
& $py -m loan_default.cost_sensitive fit "$run/predictions.csv" --output "$run/cost_rules.json"
& $py -m loan_default.cost_sensitive compare "$run/test_predictions.csv" --rules "$run/cost_rules.json" --output "$run/test_policy_costs.csv"
```

| Miss cost : false decline cost | Frozen threshold | Approval rate | Missed adverse | False declines | Cost / 1,000 | At 0.50 | Approve all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5:1 | 0.1681 | 94.49% | 1,244 | 782 | 389.0 | 403.8 | 403.6 |
| 10:1 | 0.0777 | 59.64% | 519 | 6,331 | 640.1 | 807.4 | 807.2 |
| 20:1 | 0.0505 | 27.32% | 157 | 11,786 | 829.2 | 1,614.6 | 1,614.4 |

Higher assumed costs for missed cases led to lower thresholds, which caught more adverse cases and also declined more non-adverse ones. Under the 10:1 assumption, a threshold of roughly 0.078 reduced simulated test cost from 807.4 to 640.1 units per 1,000, a reduction of about 21%. Consider that setting for further validation and review the impact of 6,331 false declines. These results use the dataset's payment-difficulty proxy and illustrative costs.

[Full held-out policy comparison](tables/test_policy_costs.csv)
