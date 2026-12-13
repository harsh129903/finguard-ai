from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


def profile_transactions(df: pd.DataFrame) -> dict[str, Any]:
    missing_counts = df.isna().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_by_column": {k: int(v) for k, v in missing_counts.items() if v > 0},
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
    }


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # 1. Remove exact duplicate rows
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    # 2. Parse timestamp safely
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce")
    cleaned = cleaned.dropna(subset=["timestamp"]).reset_index(drop=True)

    # 3. Clean categorical missing values
    cleaned["merchant_category"] = cleaned["merchant_category"].fillna("Unknown").astype(str)
    cleaned["channel"] = cleaned["channel"].fillna("Unknown").astype(str)

    # 4. Impute missing amount using category median, then global median fallback
    cat_medians = cleaned.groupby("merchant_category")["amount"].transform("median")
    global_median = cleaned["amount"].median()
    cleaned["amount"] = cleaned["amount"].fillna(cat_medians).fillna(global_median)

    # 5. Ensure numeric columns are clean and non-negative
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce").clip(lower=0.01)
    cleaned["account_age_days"] = pd.to_numeric(cleaned["account_age_days"], errors="coerce").fillna(1).clip(lower=1)
    cleaned["tx_count_24h"] = pd.to_numeric(cleaned["tx_count_24h"], errors="coerce").fillna(1).clip(lower=1)
    cleaned["is_fraud"] = pd.to_numeric(cleaned["is_fraud"], errors="coerce").fillna(0).astype(int)

    # 6. Feature engineering for downstream ML & analytics
    cleaned["hour_of_day"] = cleaned["timestamp"].dt.hour
    cleaned["day_of_week"] = cleaned["timestamp"].dt.dayofweek
    cleaned["log_amount"] = np.log1p(cleaned["amount"])
    cleaned["amount_to_age_ratio"] = cleaned["amount"] / (cleaned["account_age_days"] + 1.0)

    cleaning_summary = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "duplicates_removed": int(duplicates_removed),
        "remaining_nulls": int(cleaned.isna().sum().sum()),
    }
    return cleaned, cleaning_summary


def run_statistical_tests(cleaned_df: pd.DataFrame) -> dict[str, Any]:
    fraud_amt = cleaned_df.loc[cleaned_df["is_fraud"] == 1, "amount"]
    normal_amt = cleaned_df.loc[cleaned_df["is_fraud"] == 0, "amount"]

    t_stat, t_pvalue = stats.ttest_ind(fraud_amt, normal_amt, equal_var=False)
    u_stat, u_pvalue = stats.mannwhitneyu(fraud_amt, normal_amt, alternative="two-sided")

    return {
        "fraud_count": int(len(fraud_amt)),
        "normal_count": int(len(normal_amt)),
        "fraud_median_amount": round(float(fraud_amt.median()), 2),
        "normal_median_amount": round(float(normal_amt.median()), 2),
        "welch_t_stat": round(float(t_stat), 4),
        "welch_p_value": float(t_pvalue),
        "mannwhitney_u_stat": float(u_stat),
        "mannwhitney_p_value": float(u_pvalue),
        "statistically_significant_0_05": bool(u_pvalue < 0.05),
    }


def load_and_prepare(csv_path: str = "data/transactions.csv") -> dict[str, Any]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run src/generate_data.py first.")

    raw_df = pd.read_csv(path)
    raw_profile = profile_transactions(raw_df)
    cleaned_df, cleaning_summary = clean_transactions(raw_df)
    stats_results = run_statistical_tests(cleaned_df)

    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "raw_profile": raw_profile,
        "cleaning_summary": cleaning_summary,
        "stats_results": stats_results,
    }


if __name__ == "__main__":
    result = load_and_prepare()
    print("RAW PROFILE:", result["raw_profile"])
    print("CLEANING SUMMARY:", result["cleaning_summary"])
    print("STATS RESULTS:", result["stats_results"])