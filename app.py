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
from src.model_registry import (
    build_sar_audit_markdown,
    run_drift_audit,
    save_model_bundle,
)
from src.sql_copilot import answer_natural_language_query, validate_read_only_sql

st.set_page_config(
    page_title="FinGuard AI | Risk & Fraud Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(6, 11, 25, 0.72);
        backdrop-filter: blur(12px);
    }

    .stApp {
        background:
            radial-gradient(900px 420px at 12% -6%, rgba(56, 189, 248, 0.14), transparent 60%),
            radial-gradient(760px 380px at 92% 4%, rgba(16, 185, 129, 0.10), transparent 55%),
            linear-gradient(180deg, #060B19 0%, #0B1224 52%, #080E1C 100%);
        color: #E2E8F0;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091022 0%, #0D162C 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }

    .fg-command-bar {
        position: relative;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(17, 34, 64, 0.84) 60%, rgba(13, 42, 58, 0.88) 100%);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 18px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 20px 40px -15px rgba(2, 6, 23, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }

    .fg-top-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin-bottom: 10px;
    }

    .fg-live-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.35);
        color: #6EE7B7;
        padding: 4px 12px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11.5px;
        font-weight: 600;
        letter-spacing: 0.3px;
    }

    .fg-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34D399;
        box-shadow: 0 0 8px #34D399;
        display: inline-block;
    }

    .fg-meta-chip {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11.5px;
        color: #93C5FD;
        background: rgba(59, 130, 246, 0.12);
        border: 1px solid rgba(96, 165, 250, 0.25);
        padding: 4px 12px;
        border-radius: 999px;
    }

    .fg-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 28px;
        font-weight: 800;
        letter-spacing: -0.5px;
        background: linear-gradient(90deg, #F8FAFC 0%, #BAE6FD 65%, #6EE7B7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 2px 0 6px 0;
    }

    .fg-subtitle {
        color: #94A3B8;
        font-size: 13.5px;
        line-height: 1.5;
    }

    .kpi-glass {
        background: linear-gradient(180deg, rgba(17, 26, 46, 0.92) 0%, rgba(12, 19, 36, 0.95) 100%);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 16px;
        padding: 16px 18px;
        transition: all 0.22s ease;
        box-shadow: 0 10px 24px -12px rgba(0, 0, 0, 0.6);
        position: relative;
        overflow: hidden;
    }

    .kpi-glass:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.45);
        box-shadow: 0 14px 28px -10px rgba(14, 165, 233, 0.22);
    }

    .kpi-accent-cyan { border-top: 3px solid #38BDF8; }
    .kpi-accent-amber { border-top: 3px solid #F59E0B; }
    .kpi-accent-rose { border-top: 3px solid #FB7185; }
    .kpi-accent-emerald { border-top: 3px solid #34D399; }
    .kpi-accent-violet { border-top: 3px solid #A78BFA; }

    .kpi-label {
        color: #94A3B8;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.75px;
    }

    .kpi-number {
        font-family: 'JetBrains Mono', monospace;
        color: #F8FAFC;
        font-size: 24px;
        font-weight: 700;
        margin: 6px 0 4px 0;
        letter-spacing: -0.4px;
    }

    .kpi-foot {
        color: #7DD3FC;
        font-size: 12px;
        font-weight: 500;
    }

    .panel-shell {
        background: rgba(15, 23, 42, 0.74);
        border: 1px solid rgba(148, 163, 184, 0.13);
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 10px 26px -14px rgba(0, 0, 0, 0.65);
    }

    .reason-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.14);
        color: #FCD34D;
        border: 1px solid rgba(251, 191, 36, 0.35);
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 11.5px;
        font-weight: 500;
        margin: 3px 5px 3px 0;
    }

    .sev-critical {
        background: rgba(244, 63, 94, 0.18);
        color: #FDA4AF;
        border: 1px solid rgba(251, 113, 133, 0.45);
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 700;
    }

    .sev-high {
        background: rgba(245, 158, 11, 0.18);
        color: #FCD34D;
        border: 1px solid rgba(251, 191, 36, 0.45);
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 700;
    }

    .sev-normal {
        background: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(52, 211, 153, 0.4);
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 700;
    }

    div[data-baseweb="tab-list"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 5px;
        gap: 6px;
    }

    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 14px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_plotly(fig: go.Figure, title: str, height: int = 345) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=15, color="#F1F5F9"),
            x=0.01,
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.72)",
        plot_bgcolor="rgba(15, 23, 42, 0.0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=14, r=14, t=46, b=14),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.10)", zeroline=False),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.10)", zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11.5)),
    )
    return fig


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
        reasons.append(f"Off-Hours Window ({int(row['hour_of_day']):02d}:00)")
    if int(row.get("is_anomaly", 0)) == 1:
        reasons.append("Isolation Forest Structural Outlier")
    if not reasons:
        reasons.append("Normal Behavioral Baseline")
    return reasons


with st.sidebar:
    st.markdown("### 🛡️ FinGuard AI")
    st.caption("Enterprise Risk & Governance Engine")
    gemini_key = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        placeholder="Paste key or leave blank",
        help="Uses Gemini 2.5 Flash for NL-to-SQL when provided; falls back cleanly to deterministic SQL.",
    )
    st.divider()
    contamination = st.slider("Anomaly Sensitivity", 0.01, 0.10, 0.04, 0.01)
    optuna_trials = st.slider("Optuna Search Trials", 5, 25, 10, 1)
    run_btn = st.button("Re-Train & Persist Model", type="primary", use_container_width=True)

if "fg_data" not in st.session_state or run_btn:
    with st.spinner("Executing ETL, hypothesis tests, and Optuna risk modeling..."):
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
saved_meta = save_model_bundle(serving["pipeline"], metrics, stats_res)
drift_df = run_drift_audit(df)
sar_md = build_sar_audit_markdown(df, clean_sum, stats_res, metrics, st.session_state["reviews"])
reviewed_total = len(st.session_state["reviews"])

with st.sidebar:
    st.divider()
    st.download_button(
        "⬇️ Download SAR Audit Report (.md)",
        data=sar_md.encode("utf-8"),
        file_name="FinGuard_SAR_Audit_Report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    st.markdown(
        f"""
        <div style="background: rgba(15,23,42,0.7); border: 1px solid rgba(148,163,184,0.16); border-radius: 10px; padding: 10px 12px; margin-top: 8px; font-size: 11.5px; color: #94A3B8;">
            <div style="color: #E2E8F0; font-weight: 600; margin-bottom: 4px;">Model Registry Status</div>
            <div>Artifact: <code>models/finguard_rf.joblib</code></div>
            <div>Synced: {saved_meta['saved_at_utc']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div class="fg-command-bar">
        <div class="fg-top-row">
            <span class="fg-live-chip"><span class="fg-dot"></span> ENGINE ONLINE • {data['elapsed']}s • ROC-AUC {serving['roc_auc']:.4f}</span>
            <span class="fg-meta-chip">CASES REVIEWED: {reviewed_total} &nbsp;|&nbsp; GUARDRAIL: READ-ONLY DUCKDB</span>
        </div>
        <div class="fg-title">FinGuard AI — Transaction Risk &amp; SQL Governance Studio</div>
        <div class="fg-subtitle">
            Automated Data Hygiene • SciPy Hypothesis Verification • Explainable Hybrid Risk Scoring • PSI Drift Telemetry • Threshold Simulator &amp; Natural-Language SQL Copilot
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""<div class="kpi-glass kpi-accent-cyan"><div class="kpi-label">Verified Records</div><div class="kpi-number">{clean_sum['final_rows']:,}</div><div class="kpi-foot">{clean_sum['duplicates_removed']} dupes removed • 0 nulls</div></div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-glass kpi-accent-amber"><div class="kpi-label">Flagged Anomalies</div><div class="kpi-number">{int(df['is_anomaly'].sum()):,}</div><div class="kpi-foot">{int((df['risk_level']=='Critical').sum())} critical severity alerts</div></div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-glass kpi-accent-rose"><div class="kpi-label">At-Risk Exposure</div><div class="kpi-number">₹{df.loc[df['is_anomaly']==1, 'amount'].sum():,.0f}</div><div class="kpi-foot">Anomalous volume intercepted</div></div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-glass kpi-accent-emerald"><div class="kpi-label">Optuna RF F1-Score</div><div class="kpi-number">{metrics['f1_score']:.4f}</div><div class="kpi-foot">Precision {metrics['precision']:.3f} • Recall {metrics['recall']:.3f}</div></div>""",
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""<div class="kpi-glass kpi-accent-violet"><div class="kpi-label">Mann-Whitney p</div><div class="kpi-number">{stats_res['mannwhitney_p_value']:.2e}</div><div class="kpi-foot">₹{stats_res['fraud_median_amount']:,.0f} vs ₹{stats_res['normal_median_amount']:,.0f} median</div></div>""",
        unsafe_allow_html=True,
    )

st.write("")

t1, t2, t3, t4, t5 = st.tabs(
    [
        "📊 Overview & Drift Telemetry",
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
            color_continuous_scale=["#0EA5E9", "#10B981", "#F59E0B"],
            text="anomalies",
            labels={"anomalies": "Flagged Anomalies", "merchant_category": "", "avg_risk": "Avg Risk"},
        )
        fig1.update_traces(marker_line_width=0, textposition="outside")
        st.plotly_chart(style_plotly(fig1, "Anomalies & Mean Risk by Merchant Category", 350), use_container_width=True)

    with c_b:
        ch_df = df[df["is_anomaly"] == 1].groupby("channel", as_index=False).agg(exposure=("amount", "sum"))
        fig2 = px.pie(
            ch_df,
            names="channel",
            values="exposure",
            hole=0.62,
            color_discrete_sequence=["#38BDF8", "#34D399", "#F59E0B", "#A78BFA"],
        )
        fig2.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_plotly(fig2, "Flagged Exposure Share by Payment Channel", 350), use_container_width=True)

    c_c, c_d = st.columns([1, 1.25])
    with c_c:
        fig3 = px.bar(
            serving["fi_df"].sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
            labels={"importance": "Relative Importance", "feature": ""},
            color_discrete_sequence=["#38BDF8"],
        )
        st.plotly_chart(style_plotly(fig3, "Top Predictive Risk Features", 330), use_container_width=True)

    with c_d:
        st.markdown('<div class="panel-shell">', unsafe_allow_html=True)
        st.markdown("##### Population Stability Index (PSI) Feature Drift Monitor")
        st.caption("PSI < 0.10 confirms distribution stability between baseline and recent transaction windows.")
        st.dataframe(drift_df, use_container_width=True, hide_index=True)

        st.markdown("##### Statistical & Model Governance Audit")
        summary_rows = [
            {"Control Check": "Row Deduplication", "Result": f"{clean_sum['initial_rows']:,} raw → {clean_sum['final_rows']:,} clean ({clean_sum['duplicates_removed']} removed)"},
            {"Control Check": "Median Amount Shift", "Result": f"Flagged ₹{stats_res['fraud_median_amount']:,.2f} vs Normal ₹{stats_res['normal_median_amount']:,.2f}"},
            {"Control Check": "ROC-AUC / F1-Score", "Result": f"AUC {serving['roc_auc']:.4f} | F1 {metrics['f1_score']:.4f}"},
            {"Control Check": "Optuna Best Params", "Result": json.dumps(metrics["best_params"])},
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

with t2:
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1, 1.1])
    with f1:
        sel_levels = st.multiselect("Risk Severity", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
    with f2:
        sel_cats = st.multiselect("Merchant Category", sorted(df["merchant_category"].unique()), default=sorted(df["merchant_category"].unique()))
    with f3:
        min_r = st.slider("Minimum Risk Score", 0.0, 1.0, 0.50, 0.05)
    with f4:
        search_id = st.text_input("Search Transaction ID", placeholder="e.g. TXN_0001")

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
            height=380,
            column_config={
                "fraud_risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0.0, max_value=1.0, format="%.3f"),
                "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
            },
        )
        st.download_button(
            "⬇️ Export Filtered Triage Queue (CSV)",
            data=view_df[show_cols + ["anomaly_score", "account_age_days", "tx_count_24h"]].to_csv(index=False).encode("utf-8"),
            file_name="finguard_filtered_transactions.csv",
            mime="text/csv",
        )

    with right_insp:
        st.markdown('<div class="panel-shell">', unsafe_allow_html=True)
        st.markdown("##### Explainable Case Inspector")
        if len(view_df) > 0:
            picked_id = st.selectbox("Select Transaction ID", view_df["transaction_id"].head(100).tolist())
            rec = df[df["transaction_id"] == picked_id].iloc[0]
            sev_cls = "sev-critical" if rec["risk_level"] == "Critical" else ("sev-high" if rec["risk_level"] == "High" else "sev-normal")
            st.markdown(
                f"**{rec['transaction_id']}** &nbsp;<span class='{sev_cls}'>{rec['risk_level'].upper()}</span> &nbsp;•&nbsp; `{rec['merchant_category']}` via `{rec['channel']}`",
                unsafe_allow_html=True,
            )
            st.write(f"**Amount:** `₹{rec['amount']:,.2f}` | **24h Velocity:** `{int(rec['tx_count_24h'])}` | **Account Age:** `{int(rec['account_age_days'])}d`")
            st.write(f"**Fraud Probability:** `{rec['fraud_risk_score']:.4f}` | **Anomaly Score:** `{rec['anomaly_score']:.4f}`")

            reasons = derive_reason_codes(rec, stats_res["normal_median_amount"])
            pills_html = "".join(f'<span class="reason-badge">{r}</span>' for r in reasons)
            st.markdown(f"**Triggered Risk Drivers:**<br>{pills_html}", unsafe_allow_html=True)
            st.write("")

            status_opts = ["Pending", "Escalate to SAR", "Hold for Review", "Safe / Cleared"]
            cur_status = rec["review_status"] if rec["review_status"] in status_opts else "Pending"
            new_status = st.selectbox("Analyst Disposition", status_opts, index=status_opts.index(cur_status))
            if st.button("Save Case Disposition", type="primary", use_container_width=True):
                st.session_state["reviews"][picked_id] = new_status
                st.toast(f"Saved disposition for {picked_id}: {new_status}")
                st.rerun()
        else:
            st.info("No transactions match the current filter criteria.")
        st.markdown("</div>", unsafe_allow_html=True)

with t3:
    st.markdown("##### Decision Threshold & Fraud Loss Prevention Simulator")
    thresh = st.slider("Classification Probability Cutoff", 0.10, 0.95, 0.50, 0.05)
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
    sc4.metric("Prevented Fraud Loss", f"₹{prevented_inr:,.0f}", f"Missed: ₹{missed_inr:,.0f}")

    cm_fig = px.imshow(
        [[tn, fp], [fn, tp]],
        x=["Predicted Normal", "Predicted Fraud"],
        y=["Actual Normal", "Actual Fraud"],
        text_auto=True,
        color_continuous_scale=["#0F172A", "#0284C7", "#38BDF8"],
    )
    st.plotly_chart(style_plotly(cm_fig, f"Holdout Confusion Matrix (Cutoff = {thresh:.2f})", 340), use_container_width=True)

with t4:
    st.markdown("##### Real-Time Batch Transaction Risk Scoring")
    sample_cols = ["transaction_id", "amount", "merchant_category", "channel", "account_age_days", "tx_count_24h", "hour_of_day"]
    sample_csv = df[sample_cols].head(15).to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Sample Batch Template (15 Rows)",
        data=sample_csv,
        file_name="finguard_sample_batch.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Transaction Batch CSV", type=["csv"])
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

            st.success(f"Scored {len(scored_batch):,} transactions in real time.")
            out_cols = ["transaction_id", "risk_level", "fraud_risk_score", "amount", "merchant_category", "channel", "tx_count_24h", "account_age_days"]
            st.dataframe(scored_batch[out_cols], use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Scored Batch CSV",
                data=scored_batch[out_cols].to_csv(index=False).encode("utf-8"),
                file_name="finguard_scored_batch.csv",
                mime="text/csv",
            )

with t5:
    st.markdown("##### Natural-Language Read-Only DuckDB SQL Copilot")
    q_b1, q_b2, q_b3 = st.columns(3)
    if q_b1.button("Top Risk Categories", use_container_width=True):
        st.session_state["sql_q"] = "Which merchant category has the most anomalies and highest average risk score?"
    if q_b2.button("Channel Exposure Split", use_container_width=True):
        st.session_state["sql_q"] = "Compare total transaction amount and anomaly counts across payment channels."
    if q_b3.button("Top 15 Risky Txns", use_container_width=True):
        st.session_state["sql_q"] = "Show top 15 highest risk transactions with amount, merchant_category, and channel."

    user_q = st.text_input(
        "Ask a risk or compliance question in plain English",
        value=st.session_state.get("sql_q", "Which merchant category has the most anomalies and highest average risk score?"),
    )
    if st.button("Execute SQL Copilot", type="primary"):
        t_q = time.perf_counter()
        res = answer_natural_language_query(user_q, df, api_key=gemini_key)
        q_ms = round((time.perf_counter() - t_q) * 1000, 1)
        st.success(f"**Engine:** `{res['mode']}` | **Latency:** `{q_ms} ms` — {res['explanation']}")
        st.code(res["sql"], language="sql")
        st.dataframe(res["result_df"], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("##### Read-Only SQL Security Guardrail Sandbox")
    g1, g2, g3 = st.columns(3)
    if g1.button("Test Safe SELECT", use_container_width=True):
        st.session_state["guard_sql"] = "SELECT channel, COUNT(*) AS txns, ROUND(AVG(fraud_risk_score), 4) AS avg_risk FROM transactions GROUP BY channel"
    if g2.button("Test Blocked DROP", use_container_width=True):
        st.session_state["guard_sql"] = "DROP TABLE transactions"
    if g3.button("Test Blocked Injection", use_container_width=True):
        st.session_state["guard_sql"] = "SELECT * FROM transactions LIMIT 5; DELETE FROM transactions"

    sample_sql = st.text_area(
        "SQL Query to Validate",
        value=st.session_state.get(
            "guard_sql",
            "SELECT channel, COUNT(*) AS txns, ROUND(AVG(fraud_risk_score), 4) AS avg_risk FROM transactions GROUP BY channel",
        ),
        height=85,
    )
    if st.button("Validate Query Safety"):
        allowed, reason = validate_read_only_sql(sample_sql)
        if allowed:
            st.success(f"Safe Read-Only Query: `{reason}`")
        else:
            st.error(f"Blocked Unsafe Query: {reason}")
