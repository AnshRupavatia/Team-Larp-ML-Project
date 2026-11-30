"""Load lender data, enforce cohort/leakage rules, and produce reproducible splits."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from loan_default.config import (
    DATASET_PROFILES, DEFAULT_SAMPLE_SIZE, DEFAULT_SPLITS_DIR, DatasetProfile,
    HOME_CREDIT_TIMING_UNCERTAIN, INTERNAL_RESERVED_COLS, MIN_BORROWERS, MIN_FEATURES,
    RANDOM_SEED, SENTINEL_STRINGS, TEST_SIZE, TRAIN_SIZE, VALIDATION_SIZE,
)

@dataclass
class AuditSummary:
    """Row and feature counts recorded at each cohort-filtering stage."""

    profile_name: str
    raw_rows: int
    raw_columns: int
    excluded_missing_borrower_id: int
    excluded_repeated_borrowers: int
    excluded_unresolved_outcome: int
    eligible_distinct_borrowers: int
    eligible_prevalence: float
    retained_borrowers: int
    retained_prevalence: float
    sampled: bool
    sample_seed: int
    retained_feature_count: int
    split_counts: dict[str, int]
    split_prevalence: dict[str, float]


@dataclass
class PreparedDataset:
    """Clean, deduplicated, split dataset ready for preprocessing and training."""

    splits: dict[str, pd.DataFrame]
    feature_cols: list[str]
    income_col: str
    audit: AuditSummary
    feature_decisions: list[dict[str, str]]
    manifest: pd.DataFrame


def clean_sentinels(
    df: pd.DataFrame,
    percent_cols: Iterable[str] = (),
    extra_sentinel_strings: Iterable[str] = (),
    numeric_sentinels: dict[str, tuple[float, ...]] | None = None,
) -> pd.DataFrame:
    """Normalize whitespace, documented sentinel strings, numeric sentinels, and percent strings."""
    cleaned = df.copy()
    percent_set = set(percent_cols)
    sentinel_strings = SENTINEL_STRINGS | {s.lower() for s in extra_sentinel_strings}
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            series = cleaned[col].astype("string").str.strip()
            lowered = series.str.lower()
            series = series.mask(lowered.isin(sentinel_strings), pd.NA)
            if col in percent_set:
                series = series.str.rstrip("%").str.strip()
                cleaned[col] = pd.to_numeric(series, errors="coerce")
            else:
                # Convert purely numeric object columns (e.g., after sentinel cleanup) cleanly.
                numeric = pd.to_numeric(series, errors="coerce")
                non_null = series.notna().sum()
                if non_null > 0 and numeric.notna().sum() == non_null:
                    cleaned[col] = numeric
                else:
                    cleaned[col] = series.astype(object).where(series.notna(), np.nan)
    if numeric_sentinels:
        for col, values in numeric_sentinels.items():
            if col in cleaned.columns and values:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").replace(list(values), np.nan)
    return cleaned


def prepare_cohort(
    raw_df: pd.DataFrame,
    profile: DatasetProfile,
    max_rows: int | None = None,
    seed: int = RANDOM_SEED,
    min_borrowers: int = 0,
) -> tuple[pd.DataFrame, AuditSummary]:
    """Filter missing keys, deduplicate borrowers without label leakage, and map outcomes."""
    for required_col in (profile.borrower_id_col, profile.label_col):
        if required_col not in raw_df.columns:
            raise ValueError(f"Missing required source column: {required_col}")

    df = clean_sentinels(
        raw_df,
        percent_cols=profile.percent_cols,
        extra_sentinel_strings=profile.extra_sentinel_strings,
        numeric_sentinels=profile.numeric_sentinels,
    )
    raw_rows, raw_cols = len(df), len(df.columns)

    # 1. Exclude records without a verified borrower key.
    borrower_series = raw_df[profile.borrower_id_col].astype("string").str.strip()
    missing_keys = SENTINEL_STRINGS | profile.extra_sentinel_strings
    has_key = borrower_series.notna() & ~borrower_series.str.lower().isin(missing_keys)
    excluded_missing_key = int((~has_key).sum())
    df = df.loc[has_key].copy()
    df["borrower_id"] = borrower_series.loc[has_key]

    # 2. Deduplicate repeated borrowers using a label-independent rule (earliest date).
    df["_row_order"] = np.arange(len(df))
    if profile.date_col and profile.date_col in df.columns:
        df["_sort_date"] = pd.to_datetime(df[profile.date_col], errors="coerce")
        df = df.sort_values(
            by=["borrower_id", "_sort_date", "_row_order"],
            ascending=[True, True, True],
            na_position="last",
            kind="mergesort",
        )
    else:
        df = df.sort_values(by=["borrower_id", "_row_order"], ascending=[True, True], kind="mergesort")

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["borrower_id"], keep="first").copy()
    excluded_repeated = before_dedup - len(df)
    df = df.drop(columns=[c for c in ("_row_order", "_sort_date") if c in df.columns])

    # 3. Apply outcome eligibility to the retained index record.
    pos_set = {str(v).strip() for v in profile.positive_labels}
    neg_set = {str(v).strip() for v in profile.negative_labels}
    labels = df[profile.label_col].astype(str).str.strip()
    is_pos = df[profile.label_col].notna() & labels.isin(pos_set)
    is_neg = df[profile.label_col].notna() & labels.isin(neg_set)
    eligible_mask = is_pos | is_neg
    excluded_unresolved = int((~eligible_mask).sum())
    df = df.loc[eligible_mask].copy()
    df["target"] = np.where(is_pos.loc[eligible_mask], 1, 0).astype(int)

    if df["borrower_id"].isna().any() or not df["borrower_id"].is_unique:
        raise AssertionError("Cohort invariant violated: borrower_id must be unique and non-missing")

    eligible_count = len(df)
    if eligible_count < min_borrowers:
        raise ValueError(
            f"Eligible distinct borrowers ({eligible_count}) below required minimum ({min_borrowers})"
        )
    if df["target"].nunique() != 2:
        raise ValueError("Eligible cohort must contain both outcome classes (0 and 1)")

    eligible_prev = float(df["target"].mean())

    # 4. Optional fixed-seed stratified sampling.
    sampled = False
    if max_rows is not None and eligible_count > max_rows:
        if max_rows < min_borrowers:
            raise ValueError(f"Sample size ({max_rows}) is below required minimum ({min_borrowers})")
        df, _ = train_test_split(
            df,
            train_size=max_rows,
            stratify=df["target"],
            random_state=seed,
        )
        df = df.copy()
        sampled = True

    audit = AuditSummary(
        profile_name=profile.name,
        raw_rows=raw_rows,
        raw_columns=raw_cols,
        excluded_missing_borrower_id=excluded_missing_key,
        excluded_repeated_borrowers=excluded_repeated,
        excluded_unresolved_outcome=excluded_unresolved,
        eligible_distinct_borrowers=eligible_count,
        eligible_prevalence=eligible_prev,
        retained_borrowers=len(df),
        retained_prevalence=float(df["target"].mean()),
        sampled=sampled,
        sample_seed=seed,
        retained_feature_count=0,
        split_counts={},
        split_prevalence={},
    )
    return df.reset_index(drop=True), audit


def select_model_features(
    df: pd.DataFrame,
    profile: DatasetProfile,
) -> tuple[list[str], list[dict[str, str]]]:
    """Exclude IDs, label sources, and post-decision columns; document every decision."""
    excluded = set(profile.excluded_cols) | set(INTERNAL_RESERVED_COLS) | {
        profile.borrower_id_col,
        profile.label_col,
    }
    if profile.date_col:
        excluded.add(profile.date_col)

    feature_cols: list[str] = []
    decisions: list[dict[str, str]] = []
    for col in df.columns:
        if col in INTERNAL_RESERVED_COLS and col not in profile.excluded_cols:
            continue
        if col == profile.borrower_id_col:
            decisions.append({
                "column_name": col,
                "role": "identifier",
                "earliest_availability": "application",
                "decision": "drop",
                "reason": "Borrower identifier mapped to internal borrower_id; never a model feature.",
            })
        elif col == profile.label_col:
            decisions.append({
                "column_name": col,
                "role": "outcome",
                "earliest_availability": "post-origination",
                "decision": "drop",
                "reason": "Outcome label source mapped to internal binary target.",
            })
        elif profile.date_col and col == profile.date_col:
            decisions.append({
                "column_name": col,
                "role": "metadata",
                "earliest_availability": "origination",
                "decision": "drop",
                "reason": "Origination date used only for index-loan deduplication.",
            })
        elif profile.name == "home_credit" and col in HOME_CREDIT_TIMING_UNCERTAIN:
            decisions.append({
                "column_name": col,
                "role": "predictor",
                "earliest_availability": "snapshot; exact timing unverified",
                "decision": "drop",
                "reason": "Availability before the lending decision is not established.",
            })
        elif col in excluded:
            decisions.append({
                "column_name": col,
                "role": "post-decision_or_id",
                "earliest_availability": "post-origination",
                "decision": "drop",
                "reason": "Excluded by decision-time leakage audit (post-approval, payment, or ID field).",
            })
        elif df[col].isna().all():
            decisions.append({
                "column_name": col,
                "role": "predictor",
                "earliest_availability": "application",
                "decision": "drop",
                "reason": "100% missing in the training split.",
            })
        else:
            feature_cols.append(col)
            decisions.append({
                "column_name": col,
                "role": "predictor",
                "earliest_availability": "decision-time",
                "decision": "keep",
                "reason": "Treated as a decision-time input for the selected dataset profile.",
            })

    if not feature_cols:
        raise ValueError("No eligible predictor columns remained after leakage audit")
    if profile.income_col not in feature_cols:
        raise ValueError(f"Expected income column '{profile.income_col}' was not retained")
    return feature_cols, decisions


def split_cohort(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    train_frac: float = TRAIN_SIZE,
    val_frac: float = VALIDATION_SIZE,
    test_frac: float = TEST_SIZE,
) -> dict[str, pd.DataFrame]:
    """Create a reproducible stratified 70/15/15 split and verify split invariants."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("Split fractions must sum to 1.0")

    train_df, temp_df = train_test_split(
        df,
        train_size=train_frac,
        stratify=df["target"],
        random_state=seed,
    )
    relative_val = val_frac / (val_frac + test_frac)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val,
        stratify=temp_df["target"],
        random_state=seed,
    )

    splits = {
        "train": train_df.copy().reset_index(drop=True),
        "validation": val_df.copy().reset_index(drop=True),
        "test": test_df.copy().reset_index(drop=True),
    }

    # Verify disjoint borrower IDs and presence of both classes in every split.
    seen_ids: set[str] = set()
    for name, part in splits.items():
        part["split"] = name
        part_ids = set(part["borrower_id"])
        if len(part_ids) != len(part):
            raise AssertionError(f"{name} contains duplicate borrower_id values")
        if seen_ids.intersection(part_ids):
            raise AssertionError(f"{name} overlaps with another split on borrower_id")
        seen_ids.update(part_ids)
        if part["target"].nunique() != 2:
            raise ValueError(f"Split '{name}' must contain both classes (0 and 1)")
    return splits


def load_and_prepare(
    input_path: Path,
    profile_name: str = "lendingclub",
    max_rows: int | None = DEFAULT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
    min_borrowers: int = 0,
    min_features: int = 0,
) -> PreparedDataset:
    """End-to-end load, cohort audit, leakage filtering, and stratified 70/15/15 split."""
    if profile_name not in DATASET_PROFILES:
        raise ValueError(f"Unknown dataset profile '{profile_name}'. Choose from {sorted(DATASET_PROFILES)}")
    profile = DATASET_PROFILES[profile_name]
    raw_df = pd.read_csv(input_path, low_memory=False, dtype={profile.borrower_id_col: "string"})
    cohort_df, audit = prepare_cohort(
        raw_df,
        profile=profile,
        max_rows=max_rows,
        seed=seed,
        min_borrowers=min_borrowers,
    )
    # Preserve adverse prevalence in the bounded real-data sample. Split before
    # making any data-dependent feature decisions, including all-missing checks.
    splits = split_cohort(cohort_df, seed=seed)
    feature_cols, decisions = select_model_features(splits["train"], profile=profile)
    if len(feature_cols) < min_features:
        raise ValueError(
            f"Retained predictor count ({len(feature_cols)}) below required minimum ({min_features})"
        )
    kept_cols = ["borrower_id", "target", *feature_cols]
    splits = {name: part[[*kept_cols, "split"]].copy() for name, part in splits.items()}

    audit.retained_feature_count = len(feature_cols)
    audit.split_counts = {name: len(part) for name, part in splits.items()}
    audit.split_prevalence = {name: float(part["target"].mean()) for name, part in splits.items()}

    manifest = pd.concat(
        [part[["borrower_id", "split", "target"]] for part in splits.values()],
        ignore_index=True,
    )
    return PreparedDataset(
        splits=splits,
        feature_cols=feature_cols,
        income_col=profile.income_col,
        audit=audit,
        feature_decisions=decisions,
        manifest=manifest,
    )


def export_prepared_data(
    prepared: PreparedDataset,
    output_dir: Path,
    features_out: Path | None = None,
    audit_out: Path | None = None,
) -> None:
    """Write split manifest, per-split borrower CSVs, and optional audit artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared.manifest.to_csv(output_dir / "split_manifest.csv", index=False)

    ordered_cols = ["borrower_id", "split", "target", *prepared.feature_cols]
    for name, part in prepared.splits.items():
        part[ordered_cols].to_csv(output_dir / f"{name}_borrowers.csv", index=False)

    (output_dir / "audit_summary.json").write_text(
        json.dumps(prepared.audit.__dict__, indent=2) + "\n",
        encoding="utf-8",
    )

    if features_out is not None:
        features_out.parent.mkdir(parents=True, exist_ok=True)
        with features_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["column_name", "role", "earliest_availability", "decision", "reason"],
            )
            writer.writeheader()
            writer.writerows(prepared.feature_decisions)

    if audit_out is not None:
        audit_out.parent.mkdir(parents=True, exist_ok=True)
        a = prepared.audit
        lines = [
            "# Data Audit and Leakage Report",
            "",
            f"- **Profile**: `{a.profile_name}`",
            f"- **Raw shape**: {a.raw_rows:,} rows x {a.raw_columns} columns",
            f"- **Excluded missing borrower key**: {a.excluded_missing_borrower_id:,}",
            f"- **Excluded repeated borrower applications (kept earliest index record)**: {a.excluded_repeated_borrowers:,}",
            f"- **Excluded unresolved outcomes**: {a.excluded_unresolved_outcome:,}",
            f"- **Eligible distinct borrowers**: {a.eligible_distinct_borrowers:,} (prevalence {a.eligible_prevalence:.4f})",
            f"- **Retained borrowers**: {a.retained_borrowers:,} (prevalence {a.retained_prevalence:.4f}, sampled={a.sampled}, seed={a.sample_seed})",
            f"- **Retained source features**: {a.retained_feature_count}",
            "",
            "## Split Summary",
            "",
            "| Split | Borrowers | Adverse Prevalence |",
            "| --- | ---: | ---: |",
            *[
                f"| {name} | {a.split_counts[name]:,} | {a.split_prevalence[name]:.4f} |"
                for name in ("train", "validation", "test")
            ],
            "",
        ]
        audit_out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Path to raw lender CSV")
    parser.add_argument("--profile", default="lendingclub", choices=sorted(DATASET_PROFILES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--no-sample", action="store_true", help="Keep all eligible borrowers without sampling")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--min-borrowers", type=int, default=MIN_BORROWERS)
    parser.add_argument("--min-features", type=int, default=MIN_FEATURES)
    parser.add_argument("--features-out", type=Path, default=None)
    parser.add_argument("--audit-out", type=Path, default=None)
    args = parser.parse_args()

    max_rows = None if args.no_sample else args.max_rows
    prepared = load_and_prepare(
        args.input_csv,
        profile_name=args.profile,
        max_rows=max_rows,
        seed=args.seed,
        min_borrowers=args.min_borrowers,
        min_features=args.min_features,
    )
    export_prepared_data(
        prepared,
        output_dir=args.output_dir,
        features_out=args.features_out,
        audit_out=args.audit_out,
    )


if __name__ == "__main__":
    main()
