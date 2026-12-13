# FinGuard AI — Transaction Anomaly Detection & Secure SQL Copilot

End-to-end financial transaction analytics, anomaly detection, and read-only natural-language SQL querying app built with Python, Pandas, NumPy, DuckDB, SciPy, Scikit-learn, Optuna, Google Gemini API, and Streamlit.

## Architecture Flow

1. **Data Generation & Profiling (`src/generate_data.py`, `src/data_pipeline.py`)**: Generates synthetic financial transactions with injected missing values, duplicates, and anomalies, then profiles, cleans, and engineers features using Pandas and NumPy.
2. **Statistical Significance (`src/data_pipeline.py`)**: Runs SciPy statistical tests (Welch's t-test and Mann-Whitney U test) on transaction amounts.
3. **Anomaly & Risk Modeling (`src/ml_models.py`)**: Runs unsupervised `IsolationForest` and trains an `Optuna`-tuned `RandomForestClassifier`, evaluating precision, recall, and F1-score.
4. **Read-Only SQL Copilot (`src/sql_copilot.py`)**: Uses Google Gemini API (when `GEMINI_API_KEY` is provided) with strict read-only `SELECT`/`WITH` validation against DuckDB and a deterministic rule-based fallback.
5. **Interactive Dashboard (`app.py`)**: Streamlit UI with KPIs, Matplotlib/Seaborn charts, high-risk table, and SQL Copilot.

## Run Locally

python -m pip install -r requirements.txt
python src\generate_data.py
python -m streamlit run app.py