# FinGuard AI — Enterprise Financial Anomaly Detection & SQL Governance Studio

[![Live App](https://img.shields.io/badge/Live_Demo-FinGuard_AI-10B981?style=for-the-badge&logo=streamlit)](https://finguard-ai-harsh.streamlit.app/)

**Live Interactive App:** https://finguard-ai-harsh.streamlit.app/

FinGuard AI is an end-to-end financial transaction risk intelligence, anomaly detection, and read-only natural-language SQL Copilot built with Python, Pandas, NumPy, SciPy, Scikit-learn, Optuna, DuckDB, FastAPI, Plotly, and Streamlit.

## Key Capabilities

- **Automated Data Profiling & Hygiene (`src/data_pipeline.py`)**: Deduplicates raw transaction feeds, imputes missing values, engineers behavioral risk ratios (`log_amount`, `amount_to_age_ratio`), and verifies statistical separation between normal and anomalous activity using Welch's t-test and Mann-Whitney U tests.
- **Hybrid Anomaly & Supervised Risk Engine (`src/ml_models.py`, `src/anomaly_pipeline.py`)**: Combines unsupervised Isolation Forest anomaly scoring with an Optuna-tuned balanced Random Forest classifier, saving trained artifacts via `joblib` (`src/model_registry.py`).
- **Explainable Triage, Drift Monitoring & What-If Lab (`src/model_registry.py`, `app.py`)**: Surfaces per-transaction reason codes, analyst case dispositions, Population Stability Index (PSI) feature drift audits, interactive threshold/PR-curve loss-prevention simulation, live single-transaction What-If & batch CSV inference, and downloadable SAR compliance reports.
- **Read-Only DuckDB SQL Governance Copilot (`src/sql_copilot.py`)**: Translates natural-language risk queries into validated read-only SQL (Gemini 2.5 Flash with deterministic rule fallback) protected against DDL/DML and multi-statement injection.
- **REST Inference Microservice (`api.py`, `Dockerfile`)**: Exposes FastAPI `/health` and `/score` endpoints backed by the persisted Optuna Random Forest model.

## Project Structure

- `app.py`: Interactive Streamlit and Plotly SOC risk intelligence console
- `api.py`: FastAPI REST inference service for real-time transaction scoring
- `Dockerfile`: Container specification for deployment
- `src/generate_data.py`: Synthetic financial transaction generator with realistic fraud patterns
- `src/data_pipeline.py`: Data cleaning, feature engineering, and SciPy hypothesis tests
- `src/ml_models.py`: Isolation Forest and Optuna hyperparameter-tuned Random Forest
- `src/anomaly_pipeline.py`: End-to-end CLI pipeline orchestrator
- `src/model_registry.py`: `joblib` model persistence, PSI drift audit, and SAR markdown report builder
- `src/sql_copilot.py`: Read-only SQL validator and natural-language query engine
- `tests/test_finguard.py`: Automated `pytest` verification suite
