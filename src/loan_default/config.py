"""Project paths and unchanged benchmark defaults."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_FILE = RAW_DATA_DIR / "application_train.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_SPLITS_DIR = PROCESSED_DATA_DIR / "primary"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_DEMO_RUN = MODELS_DIR / "primary"
DEFAULT_TRAIN_RUN = MODELS_DIR / "reproduced"
DEFAULT_MODEL_DIR = DEFAULT_DEMO_RUN / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOCAL_EDA_DIR = RESULTS_DIR / "figures" / "local-eda"
ARTIFACTS_ENV = "LOAN_ARTIFACTS"

RANDOM_SEED = 42
BORROWER_ID_COLUMN = "borrower_id"
SPLIT_COLUMN = "split"
TARGET_COLUMN = "target"
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15
DEFAULT_THRESHOLD = 0.5
DEFAULT_SAMPLE_SIZE = 120_000
MIN_BORROWERS = 100_000
MIN_FEATURES = 50
INPUT_SCHEMA_FILE = "input_schema.json"
RUN_METADATA_FILE = "run_metadata.json"
MODELS_SUBDIR = "models"
METRICS_FILE = "metrics.csv"

MODELS = (
    "pca_logistic", "decision_tree", "random_forest", "adaboost",
    "gradient_boosting", "xgboost", "logistic_reference",
)
AUDIT_MODELS = (*MODELS, "lightgbm", "catboost")
AUDIT_RUN = MODELS_DIR / "audited"
AUDIT_SPLITS = PROCESSED_DATA_DIR / "audited"
SENTINEL_STRINGS = frozenset({"", "na", "n/a", "nan", "null", "none", "?", "inf", "-inf"})
INTERNAL_RESERVED_COLS = frozenset({
    BORROWER_ID_COLUMN, SPLIT_COLUMN, TARGET_COLUMN, "y_true", "y_pred", "score", "model_id", "threshold",
})
HOME_CREDIT_TIMING_UNCERTAIN = frozenset({
    "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
})


@dataclass(frozen=True)
class DatasetProfile:
    """Source-specific column mapping and leakage exclusion rules."""

    name: str
    borrower_id_col: str
    date_col: str | None
    label_col: str
    income_col: str
    positive_labels: tuple[str, ...]
    negative_labels: tuple[str, ...]
    excluded_cols: frozenset[str] = field(default_factory=frozenset)
    percent_cols: frozenset[str] = field(default_factory=frozenset)
    extra_sentinel_strings: frozenset[str] = field(default_factory=frozenset)
    numeric_sentinels: dict[str, tuple[float, ...]] = field(default_factory=dict)


DATASET_PROFILES: dict[str, DatasetProfile] = {
    "lendingclub": DatasetProfile(
        name="lendingclub",
        borrower_id_col="member_id",
        date_col="issue_d",
        label_col="loan_status",
        income_col="annual_inc",
        positive_labels=(
            "Charged Off",
            "Default",
            "Does not meet the credit policy. Status:Charged Off",
        ),
        negative_labels=(
            "Fully Paid",
            "Does not meet the credit policy. Status:Fully Paid",
        ),
        excluded_cols=frozenset({
            "id", "member_id", "url", "desc", "title", "loan_status", "issue_d",
            "pymnt_plan", "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
            "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
            "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
            "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
            "debt_settlement_flag", "debt_settlement_flag_date", "settlement_status",
            "settlement_date", "settlement_amount", "settlement_percentage", "settlement_term",
            "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
            "deferral_term", "hardship_amount", "hardship_start_date", "hardship_end_date",
            "payment_plan_start_date", "hardship_length", "hardship_dpd", "hardship_loan_status",
            "orig_projected_additional_accrued_interest", "hardship_payoff_balance_amount",
            "hardship_last_payment_amount", "funded_amnt", "funded_amnt_inv", "policy_code",
        }),
        percent_cols=frozenset({"int_rate", "revol_util"}),
    ),
    "bondora": DatasetProfile(
        name="bondora",
        borrower_id_col="PartyId",
        date_col="LoanDate",
        label_col="Status",
        income_col="IncomeTotal",
        positive_labels=("Late", "Defaulted"),
        negative_labels=("Repaid",),
        excluded_cols=frozenset({
            "LoanId", "LoanNumber", "PartyId", "UserName", "LoanDate", "Status",
            "DefaultDate", "ContractEndDate", "LastPaymentOn", "CurrentDebtDaysPrimary",
            "CurrentDebtDaysSecondary", "PrincipalRecovery", "InterestRecovery",
            "RecoveryStage", "StageActiveSince", "PrincipalPaymentsMade",
            "InterestAndPenaltyPaymentsMade", "PrincipalBalance", "InterestAndPenaltyBalance",
            "NoOfPreviousLoansBeforeLoan", "GracePeriodStart", "GracePeriodEnd",
        }),
    ),
    "home_credit": DatasetProfile(
        name="home_credit",
        borrower_id_col="SK_ID_CURR",
        date_col=None,
        label_col="TARGET",
        income_col="AMT_INCOME_TOTAL",
        positive_labels=("1", "1.0"),
        negative_labels=("0", "0.0"),
        excluded_cols=frozenset({"SK_ID_CURR", "TARGET"}),
        extra_sentinel_strings=frozenset({"xna"}),
        numeric_sentinels={"DAYS_EMPLOYED": (365243, 365243.0)},
    ),
}
