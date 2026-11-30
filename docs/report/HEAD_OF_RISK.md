# Memo to the Head of Risk

**Sent by** Team Larp, Credit Analytics

**Date** 30 November 2026

**Subject** Review threshold under asymmetric payment-difficulty costs

For a manual-review pilot, evaluate logistic regression at the cutoff of **0.0961**, selected by minimizing cost on validation under the 10:1 scenario. The scenario assigns 10 units to a missed adverse outcome and one unit to a false flag. The labeled Home Credit outcome captures payment difficulties. The data do not provide the loss per case needed to assign a currency amount.

| Scenario on 18,000 held-out applications | Below review cutoff | Adverse missed | Non-adverse flagged | Cost units per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Approve all | 100.00% | 1,453 | 0 | 807.22 |
| Approve none | 0.00% | 0 | 16,547 | 919.28 |
| Fixed cutoff 0.50 | 100.00% | 1,453 | 0 | 807.22 |
| Validation-optimal cutoff 0.0961 | 70.35% | 674 | 4,558 | 627.67 |

The validation-optimal policy flagged 5,337 cases and captured 779 of 1,453 adverse cases. Held-out simulated cost fell by **22.24%** compared with approving all. The estimated queue is roughly 297 reviews per 1,000 applications. At 20:1 the validation cutoff falls to 0.0520, with 33.16% below cutoff on test. At 2:1 the validation optimum costs slightly more on test than approving all.

Before piloting, estimate actual false-flag and missed-outcome costs, check review capacity, verify feature timing and evaluate later applicants. At the current 10:1 logistic cutoff, the false-positive rate was 31.2% in the lower income band and 21.2% in the upper band. Review the differences together with false-negative rates, exposure mix and permissible feature use. Keep human review and agreed monitoring in the pilot design.

[All policy results](../../results/audited/tables/policies.csv) · [Income-band metrics](../../results/audited/tables/income_policy_errors.csv) · [Technical report](REPORT.md)
