import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from src.data_pipeline import load_and_prepare
from src.ml_models import run_isolation_forest, train_and_evaluate_classifier
from src.sql_copilot import answer_natural_language_query

st.set_page_config(page_title="FinGuard AI", layout="wide")
st.title("FinGuard AI — Transaction Anomaly Detection & Secure SQL Copilot")
st.caption("Data cleaning, statistical testing, Isolation Forest + Optuna Random Forest, and read-only DuckDB SQL querying.")

with st.sidebar:
    st.header("Configuration")
    gemini_key = st.text_input("Gemini API Key (optional)", type="password", help="Leave blank to use GEMINI_API_KEY env var or rule-based fallback.")
    contamination = st.slider("Isolation Forest Contamination", min_value=0.01, max_value=0.10, value=0.04, step=0.01)
    optuna_trials = st.slider("Optuna Trials", min_value=5, max_value=25, value=10, step=1)
    run_btn = st.button("Run Pipeline", type="primary")

if "pipeline_state" not in st.session_state or run_btn:
    with st.spinner("Running data pipeline, statistical tests, and ML models..."):
        prep = load_and_prepare("data/transactions.csv")
        iso_df = run_isolation_forest(prep["cleaned_df"], contamination=contamination)
        ml_out = train_and_evaluate_classifier(iso_df, n_trials=optuna_trials)
        st.session_state["pipeline_state"] = {
            "raw_profile": prep["raw_profile"],
            "cleaning_summary": prep["cleaning_summary"],
            "stats_results": prep["stats_results"],
            "scored_df": ml_out["scored_df"],
            "metrics": ml_out["metrics"],
        }

state = st.session_state["pipeline_state"]
cleaned_df = state["scored_df"]
stats_res = state["stats_results"]
metrics = state["metrics"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Cleaned Rows", f"{state['cleaning_summary']['final_rows']:,}")
c2.metric("Flagged Anomalies", f"{int(cleaned_df['is_anomaly'].sum()):,}")
c3.metric("Classifier F1-Score", f"{metrics['f1_score']:.4f}")
c4.metric("Mann-Whitney p-value", f"{stats_res['mannwhitney_p_value']:.2e}")

tab1, tab2, tab3 = st.tabs(["1. Data Health & Stats", "2. ML Risk & Anomalies", "3. AI SQL Copilot"])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Data Quality Summary")
        st.json({
            "raw_profile": state["raw_profile"],
            "cleaning_summary": state["cleaning_summary"],
        })
    with col_b:
        st.subheader("Statistical Significance (Amount)")
        st.json(stats_res)

    st.subheader("Visualizations")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.boxplot(data=cleaned_df, x="is_fraud", y="log_amount", ax=axes[0])
    axes[0].set_title("Log Amount by Fraud Flag (0=Normal, 1=Flagged)")

    cat_anom = cleaned_df.groupby("merchant_category", as_index=False)["is_anomaly"].sum().sort_values("is_anomaly", ascending=False)
    sns.barplot(data=cat_anom, x="is_anomaly", y="merchant_category", ax=axes[1])
    axes[1].set_title("Anomalies by Merchant Category")
    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    st.subheader("Random Forest Classifier Metrics (Optuna Tuned)")
    st.json(metrics)

    min_risk = st.slider("Minimum Fraud Risk Score", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
    high_risk_df = cleaned_df[cleaned_df["fraud_risk_score"] >= min_risk].sort_values("fraud_risk_score", ascending=False)
    st.write(f"Showing {len(high_risk_df)} transactions with risk score >= {min_risk:.2f}")
    st.dataframe(high_risk_df.head(50), use_container_width=True)

with tab3:
    st.subheader("Ask Questions About Transactions (Read-Only DuckDB SQL)")
    question = st.text_input(
        "Enter a question",
        value="Which merchant category has the most anomalies?",
    )
    if st.button("Ask Copilot"):
        out = answer_natural_language_query(question, cleaned_df, api_key=gemini_key)
        st.info(f"Mode: {out['mode']} — {out['explanation']}")
        st.code(out["sql"], language="sql")
        st.dataframe(out["result_df"], use_container_width=True)