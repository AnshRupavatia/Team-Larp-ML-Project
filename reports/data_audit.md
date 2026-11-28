# Data Audit and Leakage Report

## 1. Source Selection and Acceptance Evidence
- **Selected source**: Home Credit Default Risk (`application_train.csv`), profile `home_credit`
- **Source URL**: `https://www.kaggle.com/c/home-credit-default-risk/data?select=application_train.csv`
- **Access terms**: Kaggle competition dataset terms (free Kaggle account with competition rules accepted; raw CSV excluded from git via `data/raw/`).
- **Candidate comparison (§2 decision)**:
  - *LendingClub (`wordsforthewise/lending-club`, `accepted_2007_to_2018Q4.csv`)*: `2,260,701` rows x `151` columns, but `member_id` is 100% null (`0` non-null values), failing the borrower-level key requirement.
  - *Bondora (`sid321axn/bondora-peer-to-peer-lending-loan-data`)*: `179,235` rows x `112` columns, no `PartyId` column, and `UserName` has `85,087` unique values (below `100,000`); direct `bondora.com` export is access-blocked (`403`).
  - *Home Credit Default Risk (`application_train.csv`)*: Selected as the conditional alternative. `SK_ID_CURR` is 100% populated and unique (`307,511` distinct application keys), and the snapshot has `120` source predictors. Course sign-off on the application-level unit remains unconfirmed.
- **Acceptance status**: Conditional. The course requirement for one row per borrower needs source evidence or explicit instructor approval of the application-level unit. The internal field `borrower_id` holds an application key for this profile.
- **Target definition**: `TARGET` (`1` = payment difficulties, defined as a payment more than X days late on at least one of the first Y installments; `0` = all other cases in the source label).
- **Raw shape**: 307,511 rows x 122 columns
- **Reviewed file SHA-256**: `52e96b895b1112e1c853f670e58372719c8441c5ed1c57ac2f7fad559d784f5f`
- **Excluded missing application key**: 0
- **Repeated application keys**: 0. Repeat applicants cannot be identified from this key.
- **Excluded unresolved outcomes**: 0
- **Eligible distinct records**: 307,511 (adverse prevalence `0.0807`)
- **Retained records**: 120,000 (adverse prevalence `0.080725` versus `0.080729` in the raw cohort, stratified sample with `seed=42`). Median income was 147,375 in the sample and 147,150 in the raw file. Cash loans represented 90.50% of the sample and 90.48% of the raw file. The subset limits the runtime of the seven-model benchmark.
- **Retained source features**: 120 (`104` numeric, `16` categorical; `SK_ID_CURR` and `TARGET` excluded)

## 2. Sentinel Values, Missingness, and Preprocessing
- **Documented sentinels cleaned before imputation**:
  - `DAYS_EMPLOYED == 365243` (`55,374` raw rows, representing unemployed/pensioner) converted to `NaN` so median imputation and scaling are not distorted.
  - Categorical `"XNA"` (`4` rows in `CODE_GENDER`, `55,374` rows in `ORGANIZATION_TYPE`) and standard null strings converted to `NaN`.
- **Training-only missingness & imputation**:
  - Numeric features use training-fit median imputation plus explicit binary missingness indicators for numeric columns with training missingness `>= 1%` (capturing informative missingness such as `EXT_SOURCE_1`, `OWN_CAR_AGE`, `DAYS_EMPLOYED`, and housing attributes).
  - Categorical features use constant `"__missing__"` imputation and bounded `OneHotEncoder(handle_unknown="ignore", max_categories=25)`.
  - Per-feature missingness rates (overall and by outcome class) are exported in `reports/figures/eda/missingness_summary.csv`, with plots in `reports/figures/eda/`.

## 3. Feature timing and leakage

The benchmark uses the static application snapshot. The scoring assumption is that the snapshot's features are available together when the score is produced. We verified the ID and outcome are excluded and used no auxiliary installment payments, prior applications, or balance history tables. The source documents application-relative age, employment and registration fields, the start of the application process, and bureau requests during specified windows before application. [Home Credit data page](https://www.kaggle.com/c/home-credit-default-risk/data?select=application_train.csv) · [Home Credit column dictionary mirror](https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/blob/main/HomeCredit_columns_description.csv)

Two groups have weaker timing evidence. Loan amount, annuity and goods price describe the loan or financed goods, and the dictionary does not establish when values become final. The three external scores have no documented retrieval timestamp in this file. The [feature ledger](feature_decisions.csv) marks all six as timing unverified. Membership of the snapshot is insufficient to establish what was available at initial intake.

We refit XGBoost with those six fields removed, preserving the same training and validation rows, settings and pipeline design. ROC AUC fell from **0.7475 to 0.6691**, and AP fell from **0.2280 to 0.1496**, with 114 predictors remaining. The excluded fields carry substantial signal as a group. This experiment cannot establish the exact availability of those fields or show which individual field accounts for the drop. Treat the full benchmark as a retrospective snapshot comparison. A prospective run would require verified field timestamps and a fresh later cohort. [Validation sensitivity results](figures/evaluation/timing_sensitivity.csv)

## 4. Split Summary

| Split | Records | Adverse Prevalence |
| --- | ---: | ---: |
| train | 84,000 | 0.0807 |
| validation | 18,000 | 0.0807 |
| test | 18,000 | 0.0807 |
