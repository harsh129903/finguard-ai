from src.anomaly_pipeline import run_end_to_end_pipeline
from src.sql_copilot import answer_natural_language_query, validate_read_only_sql


def test_sql_guardrail_blocks_destructive_queries():
    assert validate_read_only_sql("SELECT * FROM transactions LIMIT 5")[0] is True
    assert validate_read_only_sql("DROP TABLE transactions")[0] is False
    assert validate_read_only_sql("DELETE FROM transactions WHERE amount > 100")[0] is False
    assert validate_read_only_sql("SELECT 1; DROP TABLE transactions")[0] is False


def test_end_to_end_pipeline_and_copilot():
    out = run_end_to_end_pipeline(n_trials=3)
    scored_df = out["scored_df"]
    assert len(scored_df) > 9000
    assert scored_df["fraud_risk_score"].between(0.0, 1.0).all()
    assert out["metrics"]["f1_score"] > 0.85

    ans = answer_natural_language_query("Show top 5 highest risk transactions", scored_df)
    assert len(ans["result_df"]) == 5
