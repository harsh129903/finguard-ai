# FinGuard AI — Enterprise Financial Anomaly Detection & SQL Governance Studio

FinGuard AI is an end-to-end financial transaction risk intelligence, anomaly detection, and read-only natural-language SQL Copilot built with Python, Pandas, NumPy, SciPy, Scikit-learn, Optuna, DuckDB, Plotly, and Streamlit.

## Key Capabilities

- **Automated Data Profiling & Hygiene (`src/data_pipeline.py`)**: Deduplicates raw transaction feeds, imputes missing values, engineers behavioral risk ratios (`log_amount`, `amount_to_age_ratio`), and verifies statistical separation between normal and anomalous activity using Welch's t-test and Mann-Whitney U tests.
- **Hybrid Anomaly & Supervised Risk Engine (`src/ml_models.py`, `src/anomaly_pipeline.py`)**: Combines unsupervised Isolation Forest anomaly scoring with an Optuna-tuned balanced Random Forest classifier, saving trained artifacts via `joblib` (`src/model_registry.py`).
- **Explainable Triage & Drift Monitoring (`src/model_registry.py`, `app.py`)**: Surfaces per-transaction reason codes, analyst case dispositions, Population Stability Index (PSI) feature drift audits, interactive threshold/loss-prevention simulation, batch CSV inference, and downloadable SAR/compliance audit reports.
- **Read-Only DuckDB SQL Governance Copilot (`src/sql_copilot.py`)**: Translates natural-language risk queries into validated read-only SQL (Gemini 2.5 Flash with deterministic rule fallback) protected against DDL/DML and multi-statement injection.

## Project Structure

- `app.py`: Interactive Streamlit and Plotly risk intelligence console
- `src/generate_data.py`: Synthetic financial transaction generator with realistic fraud patterns
- `src/data_pipeline.py`: Data cleaning, feature engineering, and SciPy hypothesis tests
- `src/ml_models.py`: Isolation Forest and Optuna hyperparameter-tuned Random Forest
- `src/anomaly_pipeline.py`: End-to-end CLI pipeline orchestrator
- `src/model_registry.py`: `joblib` model persistence, PSI drift audit, and SAR markdown report builder
- `src/sql_copilot.py`: Read-only SQL validator and natural-language query engine
- `tests/test_finguard.py`: Automated `pytest` verification suite
