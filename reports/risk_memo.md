# Cost-sensitive lending memo

**To: Head of Risk**

This analysis compares hypothetical lending policies on historical outcomes. In the simulation, declining a non-adverse case costs one unit of foregone return. Approving an adverse case costs 5, 10, or 20 units to reflect the possibility that credit losses exceed the return on a successful loan. These are sensitivity assumptions.

XGBoost had the highest validation ROC AUC (0.7475). The thresholds for the three ratios were selected on validation and frozen before the held-out run.

```powershell
python -m src.cost_policy fit artifacts/run/predictions.csv --output artifacts/run/cost_rules.json
python -m src.cost_policy compare artifacts/run/test_predictions.csv --rules artifacts/run/cost_rules.json --output artifacts/run/test_policy_costs.csv
```

| Miss cost : false decline cost | Frozen threshold | Approval rate | Missed adverse | False declines | Cost / 1,000 | At 0.50 | Approve all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5:1 | 0.1828 | 90.79% | 985 | 1,189 | 339.7 | 398.9 | 403.6 |
| 10:1 | 0.1105 | 77.69% | 644 | 3,206 | 535.9 | 797.6 | 807.2 |
| 20:1 | 0.0505 | 46.19% | 234 | 8,467 | 730.4 | 1,594.8 | 1,614.4 |

Higher assumed missed-outcome costs led to lower thresholds, which caught more adverse cases and also declined more non-adverse ones. Under the central 10:1 assumption, a threshold of roughly 0.11 reduced simulated test cost from 797.6 to 535.9 units per 1,000 compared with the 0.50 policy, a reduction of about 33%. Use that setting as the candidate for further validation under the 10:1 scenario and review the impact of 3,206 false declines. These results rely on the course dataset's payment-difficulty proxy and illustrative cost units.

[Full held-out policy comparison](figures/evaluation/test_policy_costs.csv)
