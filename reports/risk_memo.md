# Cost-sensitive lending memo

**To: Head of Risk**

This analysis compares hypothetical lending policies on historical outcomes. In the simulation, declining a non-adverse case costs one unit of foregone return. Approving an adverse case costs 5, 10, or 20 units to reflect the possibility that credit losses exceed the return on a successful loan. These are sensitivity assumptions.

Select the highest ROC AUC model on validation. For each ratio, choose the threshold minimizing validation cost and record it before opening the held-out test results.

```powershell
python -m src.cost_policy fit artifacts/predictions.csv --output artifacts/cost_rules.json
python -m src.cost_policy compare artifacts/predictions.csv --rules artifacts/cost_rules.json --output artifacts/test_policy_costs.csv
```

The held-out comparison reports approval rate, missed adverse outcomes, false declines, and cost per 1,000 applicants for each frozen threshold, the fixed 0.50 policy, and approve-all. Populate this memo with the observed cost differences, explain how the thresholds changed, and state a recommendation under the chosen cost assumptions once the real exports arrive.
