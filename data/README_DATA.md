# Data Audit and Leakage Report

## 1. Source and cohort
- **Selected source**: Home Credit Default Risk (`application_train.csv`), profile `home_credit`
- **Source URL**: `https://www.kaggle.com/c/home-credit-default-risk/data?select=application_train.csv`
- **Access terms**: Kaggle competition dataset terms (free Kaggle account with competition rules accepted; raw CSV excluded from git via the raw data rules in `.gitignore`).
- **Candidate comparison**:
  - *LendingClub (`wordsforthewise/lending-club`, `accepted_2007_to_2018Q4.csv`)*: `2,260,701` rows x `151` columns, but `member_id` is 100% null (`0` non-null values), failing the borrower-level key requirement.
  - *Bondora (`sid321axn/bondora-peer-to-peer-lending-loan-data`)*: `179,235` rows x `112` columns, no `PartyId` column, and `UserName` has `85,087` unique values (below `100,000`); direct `bondora.com` export is access-blocked (`403`).
  - *Home Credit Default Risk (`application_train.csv`)*: Selected source. `SK_ID_CURR` is 100% populated and unique (`307,511` distinct application keys), and the snapshot has `120` source predictors.
- **Unit of analysis**: The TA approved using unique application records for this topic. The internal field `borrower_id` stores the application key, which cannot identify repeat applicants.
- **Target definition**: `TARGET` (`1` = payment difficulties, defined as a payment more than X days late on at least one of the first Y installments; `0` = all other cases in the source label).
- **Raw shape**: 307,511 rows x 122 columns
- **Reviewed file SHA-256**: `52e96b895b1112e1c853f670e58372719c8441c5ed1c57ac2f7fad559d784f5f`
- **Excluded missing application key**: 0
- **Repeated application keys**: 0. Repeat applicants cannot be identified from this key.
- **Excluded unresolved outcomes**: 0
- **Eligible distinct records**: 307,511 (adverse prevalence `0.0807`)
- **Retained records**: 120,000 (adverse prevalence `0.080725` versus `0.080729` in the raw cohort, stratified sample with `seed=42`). Median income was 147,375 in the sample and 147,150 in the raw file. Cash loans represented 90.50% of the sample and 90.48% of the raw file. The subset limits the runtime of the nine-model benchmark.
- **Retained source features**: 114 (`98` numeric, `16` categorical). The source has 120 predictors. The primary benchmark also excludes the six fields below.

## 2. Sentinel Values, Missingness, and Preprocessing
- **Documented sentinels cleaned before imputation**:
  - `DAYS_EMPLOYED == 365243` (`55,374` raw rows, representing unemployed/pensioner) converted to `NaN` so median imputation and scaling are not distorted.
  - Categorical `"XNA"` (`4` rows in `CODE_GENDER`, `55,374` rows in `ORGANIZATION_TYPE`) and standard null strings converted to `NaN`.
- **Training-only missingness & imputation**:
  - Numeric features use training-fit median imputation. The final fit adds an indicator to each numeric field with observed training missingness, including `OWN_CAR_AGE`, `DAYS_EMPLOYED`, and housing attributes.
  - Categorical features use constant `"__missing__"` imputation and bounded `OneHotEncoder(handle_unknown="ignore", max_categories=25)`.
  - Per-feature missingness counts and rates are available overall and by outcome class. [Missingness table](../results/audited/figures/eda/missingness_summary.csv) · [Missingness plot](../results/audited/figures/eda/missingness_by_class.png)

## 3. Feature timing and leakage

The primary benchmark uses inputs from the application snapshot and assumes scoring occurs after the application is complete and before the lender decides. It excludes the ID, outcome and six fields whose availability at that point could not be established. It uses no auxiliary payment, prior application or balance history tables. The source documents application-relative age, employment and registration fields, the start of the application process, and bureau requests during specified windows before application. [Home Credit data page](https://www.kaggle.com/c/home-credit-default-risk/data?select=application_train.csv) · [Home Credit column dictionary mirror](https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/blob/main/HomeCredit_columns_description.csv)

For current applications, the credit amount entry does not distinguish a request from an approved amount. The annuity and goods price entries do not say when the recorded values were fixed. The three normalized external scores have no documented retrieval stage or date. The [feature ledger](../results/audited/tables/feature_decisions.csv) records the exclusion of all six.

In an earlier timing comparison, seven models were refit with the 114 retained predictors using identical split membership and model settings. XGBoost validation ROC AUC fell from **0.7475 to 0.6691**, and AP fell from **0.2280 to 0.1496**. The comparison measures the combined contribution of the excluded fields under those settings. An operational evaluation would require verified feature timestamps and a fresh later cohort. [Earlier timing comparison](../results/tables/timing_sensitivity.csv) · [Final benchmark](../docs/report/REPORT.md#6-model-benchmark-on-the-held-out-cohort)

## 4. Split Summary

| Split | Records | Adverse Prevalence |
| --- | ---: | ---: |
| train | 84,000 | 0.0807 |
| validation | 18,000 | 0.0807 |
| test | 18,000 | 0.0807 |

## Download and local files

Sign in to Kaggle, accept the competition rules, and download `application_train.csv` from the source URL above. Place it unchanged at `data/raw/application_train.csv`. The raw data and generated splits stay local. The repository’s small test fixture is synthetic. [Reproduction commands](../README.md#reproduce-the-final-run)
