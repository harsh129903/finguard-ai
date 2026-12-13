import json
import os
import re
from typing import Any
import duckdb
import pandas as pd

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)


def validate_read_only_sql(sql: str) -> tuple[bool, str]:
    cleaned = (sql or "").strip()
    if not cleaned:
        return False, "Empty SQL query."

    # Block multiple statements
    without_trailing_semi = cleaned.rstrip(";").strip()
    if ";" in without_trailing_semi:
        return False, "Multiple SQL statements are not allowed."

    if FORBIDDEN_SQL_PATTERN.search(without_trailing_semi):
        return False, "Only read-only SELECT/WITH queries are permitted."

    if not re.match(r"^(SELECT|WITH)\b", without_trailing_semi, re.IGNORECASE):
        return False, "Query must start with SELECT or WITH."

    return True, without_trailing_semi


def execute_safe_sql(df: pd.DataFrame, sql: str) -> pd.DataFrame:
    is_valid, safe_sql = validate_read_only_sql(sql)
    if not is_valid:
        raise ValueError(f"Blocked unsafe SQL: {safe_sql}")

    con = duckdb.connect(database=":memory:")
    try:
        con.register("transactions", df)
        return con.execute(safe_sql).fetchdf()
    finally:
        con.close()


def _rule_based_fallback(question: str, df: pd.DataFrame) -> dict[str, Any]:
    q = (question or "").lower()

    if "category" in q or "merchant" in q:
        sql = """
        SELECT
            merchant_category,
            COUNT(*) AS txn_count,
            ROUND(AVG(amount), 2) AS avg_amount,
            SUM(is_anomaly) AS anomaly_count,
            ROUND(AVG(fraud_risk_score), 4) AS avg_risk_score
        FROM transactions
        GROUP BY merchant_category
        ORDER BY anomaly_count DESC, avg_risk_score DESC
        """
        summary = "Rule-based fallback summary: Ranked merchant categories by flagged anomalies and average fraud risk score."
    elif "channel" in q or "upi" in q or "card" in q:
        sql = """
        SELECT
            channel,
            COUNT(*) AS txn_count,
            ROUND(SUM(amount), 2) AS total_amount,
            SUM(is_anomaly) AS anomaly_count
        FROM transactions
        GROUP BY channel
        ORDER BY anomaly_count DESC
        """
        summary = "Rule-based fallback summary: Breakdown of transaction volume, total amount, and anomalies by payment channel."
    else:
        sql = """
        SELECT
            transaction_id,
            merchant_category,
            channel,
            ROUND(amount, 2) AS amount,
            fraud_risk_score,
            anomaly_score
        FROM transactions
        WHERE is_anomaly = 1
        ORDER BY fraud_risk_score DESC, anomaly_score DESC
        LIMIT 15
        """
        summary = "Rule-based fallback summary: Top 15 highest-risk anomalous transactions sorted by fraud risk score and anomaly score."

    result_df = execute_safe_sql(df, sql)
    return {
        "mode": "rule_based_fallback",
        "sql": sql.strip(),
        "result_df": result_df,
        "explanation": summary,
    }


def answer_natural_language_query(question: str, df: pd.DataFrame, api_key: str | None = None) -> dict[str, Any]:
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        return _rule_based_fallback(question, df)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=resolved_key)
        schema_info = """
        Table name: transactions
        Columns:
        - transaction_id (VARCHAR)
        - timestamp (TIMESTAMP)
        - amount (DOUBLE)
        - merchant_category (VARCHAR)
        - channel (VARCHAR)
        - account_age_days (INTEGER)
        - tx_count_24h (INTEGER)
        - is_fraud (INTEGER: 0 or 1)
        - hour_of_day (INTEGER: 0-23)
        - day_of_week (INTEGER: 0-6)
        - log_amount (DOUBLE)
        - amount_to_age_ratio (DOUBLE)
        - anomaly_score (DOUBLE)
        - is_anomaly (INTEGER: 0 or 1)
        - fraud_risk_score (DOUBLE: 0.0 to 1.0)
        """
        prompt = f"""
        You are a data analytics SQL assistant for DuckDB.
        Generate ONE read-only DuckDB SQL query (SELECT or WITH only; never INSERT/UPDATE/DELETE/DROP/ALTER)
        and a concise 2-sentence business explanation based on the schema below.

        {schema_info}

        User question: {question}
        Return ONLY valid JSON with keys: "sql" and "explanation".
        """
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        parsed = json.loads(response.text or "{}")
        candidate_sql = parsed.get("sql", "")
        is_valid, _ = validate_read_only_sql(candidate_sql)
        if not is_valid:
            return _rule_based_fallback(question, df)

        result_df = execute_safe_sql(df, candidate_sql)
        return {
            "mode": "gemini_sql",
            "sql": candidate_sql.strip(),
            "result_df": result_df,
            "explanation": parsed.get("explanation", "Query executed safely against DuckDB."),
        }
    except Exception as exc:
        fallback = _rule_based_fallback(question, df)
        fallback["explanation"] = f"{fallback['explanation']} (Fallback reason: {type(exc).__name__})"
        return fallback


if __name__ == "__main__":
    from data_pipeline import load_and_prepare
    from ml_models import run_isolation_forest, train_and_evaluate_classifier

    prep = load_and_prepare()
    iso_df = run_isolation_forest(prep["cleaned_df"])
    scored = train_and_evaluate_classifier(iso_df, n_trials=6)["scored_df"]

    out = answer_natural_language_query("Which merchant category has the most anomalies?", scored)
    print("MODE:", out["mode"])
    print("ROWS RETURNED:", len(out["result_df"]))
    print(out["result_df"].head(3))