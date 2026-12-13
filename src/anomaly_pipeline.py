
from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd

from src.data_pipeline import load_and_prepare
from src.ml_models import run_isolation_forest, train_and_evaluate_classifier
from src.sql_copilot import answer_natural_language_query


def run_end_to_end_pipeline(
    csv_path: str = "data/transactions.csv",
    contamination: float = 0.04,
    n_trials: int = 10,
) -> dict[str, Any]:
    """Run data cleaning, statistical testing, Isolation Forest, and Optuna Random Forest."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")

    prepared = load_and_prepare(str(path))
    anomaly_df = run_isolation_forest(
        prepared["cleaned_df"],
        contamination=contamination,
    )
    model_output = train_and_evaluate_classifier(
        anomaly_df,
        n_trials=n_trials,
    )

    return {
        "raw_profile": prepared["raw_profile"],
        "cleaning_summary": prepared["cleaning_summary"],
        "stats_results": prepared["stats_results"],
        "scored_df": model_output["scored_df"],
        "metrics": model_output["metrics"],
    }


def main() -> None:
    result = run_end_to_end_pipeline()
    scored_df: pd.DataFrame = result["scored_df"]
    metrics: dict[str, Any] = result["metrics"]
    stats: dict[str, Any] = result["stats_results"]

    print("=== FinGuard AI End-to-End Anomaly Pipeline ===")
    print(f"Cleaned rows: {len(scored_df):,}")
    print(f"Flagged anomalies: {int(scored_df['is_anomaly'].sum()):,}")
    print(f"Mann-Whitney p-value: {stats['mannwhitney_p_value']:.4e}")
    print(f"Classifier F1-score: {metrics['f1_score']:.4f} | Best params: {metrics['best_params']}")

    sample_q = answer_natural_language_query(
        "Which merchant category has the most anomalies and highest average risk score?",
        scored_df,
    )
    print("\n--- Sample SQL Copilot Output ---")
    print(sample_q["sql"])
    print(sample_q["result_df"].to_string(index=False))


if __name__ == "__main__":
    main()
