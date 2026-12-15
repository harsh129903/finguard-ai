import io
import json
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, confusion_matrix, f1_score, precision_score, recall_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import streamlit as st

from src.data_pipeline import load_and_prepare
from src.ml_models import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    _build_preprocessor,
    run_isolation_forest,
    train_and_evaluate_classifier,
)
from src.sql_copilot import answer_natural_language_query, validate_read_only_sql

st.set_page_config(
    page_title="FinGuard AI | Enterprise Fraud & Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0B1324 0%, #111D35 100%);
        color: #E2E8F0;
    }
    .hero-box {
        background: linear-gradient(125deg, #14243E 0%, #1B365D 55%, #113D4C 100%);
        border: 1px solid #2C4A75;
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
    }
    .pill-live {
        display: inline-block;
        background: rgba(52, 211, 153, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(110, 231, 183, 0.35);
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .hero-h1 {
        font-size: 26px;
        font-weight: 700;
        color: #F8FAFC;
        margin: 8px 0 4px 0;
    }
    .hero-p {
        color: #CBD5E1;
        font-size: 13.5px;
    }
    .stat-card {
        background: #152238;
        border: 1px solid #263B5E;
        border-radius: 14px;
        padding: 15px 16px;
    }
    .stat-card:hover {
        border-color: #38BDF8;
    }
    .stat-lbl {
        color: #94A3B8;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .stat-val {
        color: #F8FAFC;
        font-size: 24px;
        font-weight: 700;
        margin-top: 4px;
    }
    .stat-sub {
        color: #7DD3FC;
        font-size: 12px;
        margin-top: 4px;
    }
    .reason-pill {
        display: inline-block;
        background: rgba(245, 158, 11, 0.15);
        color: #FCD34D;
        border: 1px solid rgba(252, 211, 77, 0.35);
        padding: 3px 10px;
        border-radius: 8px;
        font-size: 12px;
        margin: 3px 4px 3px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def fit_serving_pipeline(df: pd.DataFrame, best_params: dict):
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[features]
    y = df["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    pipe = Pipeline(
        steps=[
            ("prep", _build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                    **best_params,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    test_probs = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    roc_auc = float(auc(fpr, tpr))

    ohe_cols = list(
        pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    )
    all_cols = NUMERIC_FEATURES + ohe_cols
    fi_df = (
        pd.DataFrame({"feature": all_cols, "importance": pipe.named_steps["model"].feature_importances_})
        .sort_values("importance", ascending=False)
        .head(8)
    )
    return {
        "pipeline": pipe,
        "y_test": y_test.values,
        "test_probs": test_probs,
        "test_amounts": X_test["amount"].values,
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
        "fi_df": fi_df,
    }


def risk_bucket(score: float) -> str:
    if score >= 0.85:
        return "Critical"
    if score >= 0.60:
        return "High"
    if score >= 0.30:
        return "Medium"
    return "Low"


def derive_reason_codes(row: pd.Series, median_amt: float) -> list[str]:
    reasons = []
    if row["amount"] >= median_amt * 3.0:
        reasons.append(f"High Amount ({row['amount'] / max(median_amt, 1):.1f}x median)")
    if row["tx_count_24h"] >= 6:
        reasons.append(f"Velocity Spike ({int(row['tx_count_24h'])} txns/24h)")
    if row["account_age_days"] <= 30:
        reasons.append(f"New Account ({int(row['account_age_days'])}d old)")
    if int(row.get("hour_of_day", 12)) in (0, 1, 2, 3, 4):
        reasons.append(f"Off-Hours Activity ({int(row['hour_of_day']):02d}:00)")
    if int(row.get("is_anomaly", 0)) == 1:
        reasons.append("Isolation Forest Structural Outlier")
    if not reasons:
        reasons.append("Normal Behavioral Baseline")
    return reasons


with st.sidebar:
    st.markdown("### 🛡️ FinGuard Controls")
    gemini_key = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        placeholder="Paste key or leave blank",
        help="Uses Gemini 2.5 Flash for SQL when provided; falls back cleanly to safe rule-based SQL.",
    )
    contamination = st.slider("Anomaly Sensitivity", 0.01, 0.10, 0.04, 0.01)
    optuna_trials = st.slider("Optuna Trials", 5, 25, 10, 1)
    run_btn = st.button("Re-Train Pipeline", type="primary", use_container_width=True)

    st.divider()
    st.caption("Subsystem Telemetry")
    st.markdown("🟢 ETL & SciPy Hypothesis Tests")
    st.markdown("🟢 Isolation Forest + Optuna RF")
    st.markdown("🟢 Read-Only DuckDB Guardrail")

if "fg_data" not in st.session_state or run_btn:
    with st.spinner("Running ETL, hypothesis verification, and Optuna risk modeling..."):
        t0 = time.perf_counter()
        prep = load_and_prepare("data/transactions.csv")
        iso_df = run_isolation_forest(prep["cleaned_df"], contamination=contamination)
        ml_out = train_and_evaluate_classifier(iso_df, n_trials=optuna_trials)
        elapsed = round(time.perf_counter() - t0, 2)
        st.session_state["fg_data"] = {
            "raw_profile": prep["raw_profile"],
            "cleaning_summary": prep["cleaning_summary"],
            "stats_results": prep["stats_results"],
            "scored_df": ml_out["scored_df"],
            "metrics": ml_out["metrics"],
            "elapsed": elapsed,
        }

if "reviews" not in st.session_state:
    st.session_state["reviews"] = {}

data = st.session_state["fg_data"]
df = data["scored_df"].copy()
df["risk_level"] = df["fraud_risk_score"].apply(risk_bucket)
df["review_status"] = df["transaction_id"].map(lambda x: st.session_state["reviews"].get(x, "Pending"))

stats_res = data["stats_results"]
metrics = data["metrics"]
clean_sum = data["cleaning_summary"]
serving = fit_serving_pipeline(df, metrics["best_params"])
reviewed_total = len(st.session_state["reviews"])

st.markdown(
    f"""
    <div class="hero-box">
        <span class="pill-live">● LIVE &amp; READY &nbsp;|&nbsp; {data['elapsed']}s &nbsp;|&nbsp; ROC-AUC {serving['roc_auc']:.4f} &nbsp;|&nbsp; {reviewed_total} CASE(S) REVIEWED</span>
        <div class="hero-h1">FinGuard AI — Enterprise Transaction Risk &amp; SQL Studio</div>
        <div class="hero-p">
            Automated Data Governance • Hypothesis Verification • Explainable Hybrid ML Risk Scoring • Threshold Simulator • Batch Inference &amp; Read-Only SQL Copilot
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""<div class="stat-card"><div class="stat-lbl">Clean Rows</div><div class="stat-val">{clean_sum['final_rows']:,}</div><div class="stat-sub">{clean_sum['duplicates_removed']} dupes removed • 0 nulls</div></div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="stat-card"><div class="stat-lbl">Anomalies</div><div class="stat-val">{int(df['is_anomaly'].sum()):,}</div><div class="stat-sub">{int((df['risk_level']=='Critical').sum())} critical alerts</div></div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="stat-card"><div class="stat-lbl">Flagged Exposure</div><div class="stat-val">₹{df.loc[df['is_anomaly']==1, 'amount'].sum():,.0f}</div><div class="stat-sub">Anomalous transaction volume</div></div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="stat-card"><div class="stat-lbl">Optuna RF F1</div><div class="stat-val">{metrics['f1_score']:.4f}</div><div class="stat-sub">P {metrics['precision']:.3f} • R {metrics['recall']:.3f}</div></div>""",
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""<div class="stat-card"><div class="stat-lbl">Mann-Whitney p</div><div class="stat-val">{stats_res['mannwhitney_p_value']:.2e}</div><div class="stat-sub">₹{stats_res['fraud_median_amount']:,.0f} vs ₹{stats_res['normal_median_amount']:,.0f}</div></div>""",
        unsafe_allow_html=True,
    )

st.write("")

t1, t2, t3, t4, t5 = st.tabs(
    [
        "📊 Overview & Diagnostics",
        "🔎 Explainable Case Inspector",
        "🎛️ Threshold & Cost Simulator",
        "⚡ Live Batch Scoring",
        "💬 AI SQL Copilot & Guardrail",
    ]
)

with t1:
    c_a, c_b = st.columns([1.25, 1])
    with c_a:
        cat_df = (
            df.groupby("merchant_category", as_index=False)
            .agg(anomalies=("is_anomaly", "sum"), avg_risk=("fraud_risk_score", "mean"))
            .sort_values("anomalies", ascending=True)
        )
        fig1 = px.bar(
            cat_df,
            x="anomalies",
            y="merchant_category",
            orientation="h",
            color="avg_risk",
            color_continuous_scale="Tealgrn",
            text="anomalies",
            title="Anomalies & Average Risk by Merchant Category",
            labels={"anomalies": "Anomalies", "merchant_category": "Category", "avg_risk": "Avg Risk"},
        )
        fig1.update_layout(
            template="plotly_dark",
            paper_bgcolor="#152238",
            plot_bgcolor="#152238",
            height=350,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with c_b:
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=serving["fpr"],
                y=serving["tpr"],
                mode="lines",
                name=f"ROC Curve (AUC = {serving['roc_auc']:.4f})",
                line=dict(color="#34D399", width=2.5),
            )
        )
        fig2.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Baseline",
                line=dict(color="#64748B", dash="dash"),
            )
        )
        fig2.update_layout(
            title="Model ROC Curve (Holdout Test)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
            paper_bgcolor="#152238",
            plot_bgcolor="#152238",
            height=350,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    c_c, c_d, c_e = st.columns([1, 1, 1.1])
    with c_c:
        fig3 = px.bar(
            serving["fi_df"].sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
            title="Top Predictive Features",
            labels={"importance": "Importance", "feature": "Feature"},
            color_discrete_sequence=["#38BDF8"],
        )
        fig3.update_layout(
            template="plotly_dark",
            paper_bgcolor="#152238",
            plot_bgcolor="#152238",
            height=330,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c_d:
        med_df = pd.DataFrame(
            {
                "Group": ["Normal (0)", "Flagged (1)"],
                "Median Amount (₹)": [stats_res["normal_median_amount"], stats_res["fraud_median_amount"]],
            }
        )
        fig4 = px.bar(
            med_df,
            x="Group",
            y="Median Amount (₹)",
            color="Group",
            text_auto="₹.2f",
            title="Median Amount Shift (p < 0.05)",
            color_discrete_map={"Normal (0)": "#38BDF8", "Flagged (1)": "#F59E0B"},
        )
        fig4.update_layout(
            template="plotly_dark",
            paper_bgcolor="#152238",
            plot_bgcolor="#152238",
            showlegend=False,
            height=330,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig4, use_container_width=True)

    with c_e:
        st.markdown("##### Governance & Audit Summary")
        summary_rows = [
            {"Check": "Raw -> Clean", "Details": f"{clean_sum['initial_rows']:,} -> {clean_sum['final_rows']:,} ({clean_sum['duplicates_removed']} dupes)"},
            {"Check": "Missing Cells", "Details": f"{data['raw_profile']['total_missing_cells']} fixed -> 0 nulls"},
            {"Check": "Mann-Whitney p", "Details": f"{stats_res['mannwhitney_p_value']:.2e}"},
            {"Check": "Welch's t-Test", "Details": f"t={stats_res['welch_t_stat']}, p={stats_res['welch_p_value']:.2e}"},
            {"Check": "Optuna Params", "Details": json.dumps(metrics["best_params"])},
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True, height=280)

with t2:
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1, 1.1])
    with f1:
        sel_levels = st.multiselect("Risk Level", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
    with f2:
        sel_cats = st.multiselect("Category", sorted(df["merchant_category"].unique()), default=sorted(df["merchant_category"].unique()))
    with f3:
        min_r = st.slider("Min Risk Score", 0.0, 1.0, 0.50, 0.05)
    with f4:
        search_id = st.text_input("Search Txn ID", placeholder="e.g. TXN_0001")

    view_df = df[
        (df["risk_level"].isin(sel_levels))
        & (df["merchant_category"].isin(sel_cats))
        & (df["fraud_risk_score"] >= min_r)
    ]
    if search_id.strip():
        view_df = view_df[view_df["transaction_id"].astype(str).str.contains(search_id.strip(), case=False, na=False)]
    view_df = view_df.sort_values("fraud_risk_score", ascending=False)

    left_tbl, right_insp = st.columns([1.5, 1])
    with left_tbl:
        show_cols = ["transaction_id", "risk_level", "fraud_risk_score", "amount", "merchant_category", "channel", "review_status"]
        st.dataframe(
            view_df[show_cols].head(100),
            use_container_width=True,
            hide_index=True,
            height=360,
            column_config={
                "fraud_risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0.0, max_value=1.0, format="%.3f"),
                "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
            },
        )
        st.download_button(
            "⬇️ Download Filtered Queue (CSV)",
            data=view_df[show_cols + ["anomaly_score", "account_age_days", "tx_count_24h"]].to_csv(index=False).encode("utf-8"),
            file_name="finguard_filtered_transactions.csv",
            mime="text/csv",
        )

    with right_insp:
        st.markdown('<div class="stat-card">', unsafe_allow_html=True)
        st.markdown("##### Explainable Transaction Inspector")
        if len(view_df) > 0:
            picked_id = st.selectbox("Choose Transaction ID", view_df["transaction_id"].head(100).tolist())
            rec = df[df["transaction_id"] == picked_id].iloc[0]
            st.write(f"**Level:** `{rec['risk_level']}` | **Category:** `{rec['merchant_category']}` | **Channel:** `{rec['channel']}`")
            st.write(f"**Amount:** `₹{rec['amount']:,.2f}` | **Txns (24h):** `{int(rec['tx_count_24h'])}` | **Account Age:** `{int(rec['account_age_days'])}d`")
            st.write(f"**Risk Score:** `{rec['fraud_risk_score']:.4f}` | **Anomaly Score:** `{rec['anomaly_score']:.4f}`")

            reasons = derive_reason_codes(rec, stats_res["normal_median_amount"])
            pills_html = "".join(f'<span class="reason-pill">{r}</span>' for r in reasons)
            st.markdown(f"**Triggered Risk Signals:**<br>{pills_html}", unsafe_allow_html=True)
            st.write("")

            status_opts = ["Pending", "Escalate to SAR", "Hold for Review", "Safe / Cleared"]
            cur_status = rec["review_status"] if rec["review_status"] in status_opts else "Pending"
            new_status = st.selectbox("Analyst Disposition", status_opts, index=status_opts.index(cur_status))
            if st.button("Save Disposition", use_container_width=True):
                st.session_state["reviews"][picked_id] = new_status
                st.toast(f"Updated {picked_id} -> {new_status}")
                st.rerun()
        else:
            st.info("No rows match these filters.")
        st.markdown("</div>", unsafe_allow_html=True)

with t3:
    st.markdown("##### Decision Threshold & Fraud Loss Prevention Simulator")
    st.caption("Adjust the classification probability cutoff to inspect Precision/Recall trade-offs and prevented fraud loss on the holdout validation set.")

    thresh = st.slider("Fraud Probability Decision Threshold", 0.10, 0.95, 0.50, 0.05)
    y_true = serving["y_test"]
    y_prob = serving["test_probs"]
    amts = serving["test_amounts"]
    y_pred = (y_prob >= thresh).astype(int)

    sim_prec = precision_score(y_true, y_pred, zero_division=0)
    sim_rec = recall_score(y_true, y_pred, zero_division=0)
    sim_f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    prevented_inr = float(amts[(y_true == 1) & (y_pred == 1)].sum())
    missed_inr = float(amts[(y_true == 1) & (y_pred == 0)].sum())

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Simulated Precision", f"{sim_prec:.3f}", f"False Positives: {fp}")
    sc2.metric("Simulated Recall", f"{sim_rec:.3f}", f"Missed Frauds: {fn}")
    sc3.metric("Simulated F1-Score", f"{sim_f1:.3f}", f"True Positives: {tp}")
    sc4.metric("Prevented Fraud Volume", f"₹{prevented_inr:,.0f}", f"Missed: ₹{missed_inr:,.0f}")

    cm_fig = px.imshow(
        [[tn, fp], [fn, tp]],
        x=["Predicted Normal", "Predicted Fraud"],
        y=["Actual Normal", "Actual Fraud"],
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Confusion Matrix at Threshold = {thresh:.2f}",
    )
    cm_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#152238",
        plot_bgcolor="#152238",
        height=340,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    st.plotly_chart(cm_fig, use_container_width=True)

with t4:
    st.markdown("##### Live Batch Transaction Risk Scoring")
    st.caption("Upload a CSV with transaction features (or download the sample batch template) to score new transactions in real time.")

    sample_cols = ["transaction_id", "amount", "merchant_category", "channel", "account_age_days", "tx_count_24h", "hour_of_day"]
    sample_csv = df[sample_cols].head(15).to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Sample Batch CSV (15 Rows)",
        data=sample_csv,
        file_name="finguard_sample_batch.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Batch CSV for Live Inference", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        required = {"amount", "merchant_category", "channel", "account_age_days", "tx_count_24h", "hour_of_day"}
        missing_req = required - set(batch_df.columns)
        if missing_req:
            st.error(f"Missing required columns: {sorted(missing_req)}")
        else:
            scored_batch = batch_df.copy()
            if "transaction_id" not in scored_batch.columns:
                scored_batch["transaction_id"] = [f"BATCH_{i+1:04d}" for i in range(len(scored_batch))]
            scored_batch["log_amount"] = np.log1p(scored_batch["amount"].clip(lower=0))
            scored_batch["amount_to_age_ratio"] = scored_batch["amount"] / (scored_batch["account_age_days"] + 1.0)
            scored_batch["anomaly_score"] = 0.0
            scored_batch["is_anomaly"] = 0

            probs = serving["pipeline"].predict_proba(scored_batch[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
            scored_batch["fraud_risk_score"] = np.round(probs, 4)
            scored_batch["risk_level"] = scored_batch["fraud_risk_score"].apply(risk_bucket)

            st.success(f"Scored {len(scored_batch):,} transactions successfully.")
            out_cols = ["transaction_id", "risk_level", "fraud_risk_score", "amount", "merchant_category", "channel", "tx_count_24h", "account_age_days"]
            st.dataframe(scored_batch[out_cols], use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Scored Batch Results (CSV)",
                data=scored_batch[out_cols].to_csv(index=False).encode("utf-8"),
                file_name="finguard_scored_batch.csv",
                mime="text/csv",
            )

with t5:
    st.markdown("##### Natural-Language Read-Only DuckDB SQL Copilot")
    q_b1, q_b2, q_b3 = st.columns(3)
    if q_b1.button("Top Risk Categories", use_container_width=True):
        st.session_state["sql_q"] = "Which merchant category has the most anomalies and highest average risk score?"
    if q_b2.button("Channel Comparison", use_container_width=True):
        st.session_state["sql_q"] = "Compare total transaction amount and anomaly counts across payment channels."
    if q_b3.button("Top 15 Risky Txns", use_container_width=True):
        st.session_state["sql_q"] = "Show top 15 highest risk transactions with amount, merchant_category, and channel."

    user_q = st.text_input(
        "Ask a question in plain English",
        value=st.session_state.get("sql_q", "Which merchant category has the most anomalies and highest average risk score?"),
    )
    if st.button("Run Copilot", type="primary"):
        t_q = time.perf_counter()
        res = answer_natural_language_query(user_q, df, api_key=gemini_key)
        q_ms = round((time.perf_counter() - t_q) * 1000, 1)
        st.success(f"**Mode:** `{res['mode']}` | **Time:** `{q_ms} ms` — {res['explanation']}")
        st.code(res["sql"], language="sql")
        st.dataframe(res["result_df"], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("##### Read-Only SQL Guardrail Sandbox")
    g1, g2, g3 = st.columns(3)
    if g1.button("Test Safe SELECT", use_container_width=True):
        st.session_state["guard_sql"] = "SELECT channel, COUNT(*) AS txns, ROUND(AVG(fraud_risk_score), 4) AS avg_risk FROM transactions GROUP BY channel"
    if g2.button("Test Blocked DROP", use_container_width=True):
        st.session_state["guard_sql"] = "DROP TABLE transactions"
    if g3.button("Test Blocked Multi-Query", use_container_width=True):
        st.session_state["guard_sql"] = "SELECT * FROM transactions LIMIT 5; DELETE FROM transactions"

    sample_sql = st.text_area(
        "SQL Statement to Validate",
        value=st.session_state.get(
            "guard_sql",
            "SELECT channel, COUNT(*) AS txns, ROUND(AVG(fraud_risk_score), 4) AS avg_risk FROM transactions GROUP BY channel",
        ),
        height=85,
    )
    if st.button("Check SQL Safety"):
        allowed, reason = validate_read_only_sql(sample_sql)
        if allowed:
            st.success(f"Safe Read-Only Query: `{reason}`")
        else:
            st.error(f"Blocked Unsafe Query: {reason}")
