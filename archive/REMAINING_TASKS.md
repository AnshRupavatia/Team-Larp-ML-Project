# Submission checklist

> Historical document. Use the [current runbook](../docs/REPRODUCTION.md) for executable paths.

**Saturday, 28 November 2026 · Internal submission target: 17:00 IST.** Confirm the official cutoff in the course portal.

## Completed and verified

- Seven model benchmarks on real Home Credit data, three rubric analyses, and the optional cost memo.
- Streamlit demo verified with the saved XGBoost model. All 18 tests passed.
- [Kabir's launcher PR #6](https://github.com/AnshRupavatia/Team-Larp-ML-Project/pull/6) is included on `main` through [PR #8](https://github.com/AnshRupavatia/Team-Larp-ML-Project/pull/8). PR #5 was closed after the integration took a different PR route.
- [x] **Ansh — Verify the release on `main`.** Current release `8653df0` includes the 114-feature benchmark, README, reports, figures, and launcher. All 20 tests passed.
- [x] **Utkarsh and Kabir — Dataset eligibility recorded.** The [data audit](../data/README_DATA.md) records Kabir's report of professor approval. The original approval wording and date were not supplied. The analysis unit remains the loan application.

## Remaining tasks

- [ ] **All four — Rehearse the demo and viva.** Use the [rehearsal guide](../docs/demo_viva.md). Kabir verifies upload, scoring, and download on the presentation machine. Each member prepares to explain the full project.
- [ ] **Kabir submits, Ansh verifies.** Check the official cutoff and required files, submit the repository link and any required attachments, and save the receipt.

## Ansh's viva notes

- Gradient Boosting was selected on validation ROC AUC (0.6701). Its test ROC AUC was 0.6803. XGBoost had the highest test ROC AUC (0.6808) and average precision (0.1659).
- Gradient Boosting's shared 0.50 threshold caught none of 1,453 adverse outcomes. The 10:1 cost cutoff was chosen on validation and caught 934 on test, with 6,331 false flags.
- Removing six fields with uncertain availability reduced XGBoost's validation ROC AUC from 0.7475 to 0.6691. The 114-feature benchmark is the primary result. The 120-feature comparison is retrospective.
- Verify Kabir's submission using the portal receipt. Check that the repository link points to the final `main` and the required files are attached.
