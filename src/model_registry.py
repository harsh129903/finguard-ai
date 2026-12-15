from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path("models/finguard_rf.joblib")
META_PATH = Path("models/model_metadata.json")


def save_model_bundle(pipeline: Any, metrics: dict[str, Any], stats_results: dict[str, Any]) -> dict[str, Any]:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    payload = {
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "metrics": metrics,
        "stats_results": stats_results,
    }
    META_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_model_bundle() -> tuple[Any, dict[str, Any]] | None:
    if MODEL_PATH.exists() and META_PATH.exists():
        pipe = joblib.load(MODEL_PATH)
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        return pipe, meta
    return None


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    exp_clean = expected.dropna().to_numpy(dtype=float)
    act_clean = actual.dropna().to_numpy(dtype=float)
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(exp_clean, quantiles))
    if len(bin_edges) < 3:
        return 0.0

    exp_counts, _ = np.histogram(exp_clean, bins=bin_edges)
    act_counts, _ = np.histogram(act_clean, bins=bin_edges)

    exp_pct = np.clip(exp_counts / max(len(exp_clean), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(act_clean), 1), 1e-4, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def run_drift_audit(df: pd.DataFrame) -> pd.DataFrame:
    split_idx = int(len(df) * 0.75)
    baseline = df.iloc[:split_idx]
    recent = df.iloc[split_idx:]

    features_to_check = ["amount", "account_age_days", "tx_count_24h", "fraud_risk_score"]
    rows = []
    for feat in features_to_check:
        psi_val = compute_psi(baseline[feat], recent[feat])
        if psi_val < 0.10:
            status = "STABLE"
        elif psi_val < 0.25:
            status = "MODERATE DRIFT"
        else:
            status = "SIGNIFICANT DRIFT"

        rows.append(
            {
                "Feature": feat,
                "Baseline Mean": round(float(baseline[feat].mean()), 3),
                "Recent Window Mean": round(float(recent[feat].mean()), 3),
                "PSI Score": psi_val,
                "Drift Status": status,
            }
        )
    return pd.DataFrame(rows)


def build_sar_audit_markdown(
    df: pd.DataFrame,
    clean_sum: dict[str, Any],
    stats_res: dict[str, Any],
    metrics: dict[str, Any],
    reviews: dict[str, str],
) -> str:
    flagged_df = df[df["is_anomaly"] == 1].sort_values("fraud_risk_score", ascending=False)
    exposure = float(flagged_df["amount"].sum())
    top_cases = flagged_df.head(10)[
        ["transaction_id", "amount", "merchant_category", "channel", "fraud_risk_score"]
    ]

    lines = [
        "# FinGuard AI — Suspicious Activity & Risk Governance Audit Report",
        "",
        f"**Generated UTC:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "## 1. Executive Summary & Data Governance",
        f"- **Ingested Records:** {clean_sum['initial_rows']:,} raw -> {clean_sum['final_rows']:,} verified ({clean_sum['duplicates_removed']} duplicates removed, 0 nulls remaining)",
        f"- **Total Flagged Anomalies:** {len(flagged_df):,} ({(len(flagged_df)/max(len(df),1))*100:.2f}% rate)",
        f"- **Aggregate At-Risk Exposure:** INR {exposure:,.2f}",
        f"- **Reviewed Analyst Cases:** {len(reviews)}",
        "",
        "## 2. Statistical Significance Verification",
        f"- **Flagged vs. Normal Median Amount:** INR {stats_res['fraud_median_amount']:,.2f} vs. INR {stats_res['normal_median_amount']:,.2f}",
        f"- **Mann-Whitney U p-value:** {stats_res['mannwhitney_p_value']:.4e}",
        f"- **Welch's t-Test:** t = {stats_res['welch_t_stat']} (p = {stats_res['welch_p_value']:.4e})",
        "",
        "## 3. Model Performance (Optuna-Tuned Random Forest + Isolation Forest)",
        f"- **Precision:** {metrics['precision']:.4f} | **Recall:** {metrics['recall']:.4f} | **F1-Score:** {metrics['f1_score']:.4f}",
        f"- **Best Hyperparameters:** `{json.dumps(metrics['best_params'])}`",
        "",
        "## 4. Top 10 High-Priority Flagged Transactions",
        "",
        "| Transaction ID | Amount (INR) | Category | Channel | Fraud Risk Score | Analyst Disposition |",
        "|---|---:|---|---|---:|---|",
    ]

    for row in top_cases.itertuples(index=False):
        disp = reviews.get(row.transaction_id, "Pending")
        lines.append(
            f"| {row.transaction_id} | {row.amount:,.2f} | {row.merchant_category} | {row.channel} | {row.fraud_risk_score:.4f} | {disp} |"
        )

    return "\n".join(lines) + "\n"
