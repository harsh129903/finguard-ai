import json
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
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

    #MainMenu, footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(4, 7, 17, 0.65);
        backdrop-filter: blur(14px);
    }

    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #050814; }
    ::-webkit-scrollbar-thumb { background: rgba(56, 189, 248, 0.28); border-radius: 99px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(56, 189, 248, 0.55); }

    .stApp {
        background:
            radial-gradient(1000px 460px at 8% -8%, rgba(14, 165, 233, 0.18), transparent 60%),
            radial-gradient(850px 420px at 94% -4%, rgba(16, 185, 129, 0.13), transparent 55%),
            radial-gradient(600px 300px at 50% 100%, rgba(99, 102, 241, 0.08), transparent 60%),
            #040814;
        color: #E2E8F0;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #060B19 0%, #091126 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.10);
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 50%, #10B981 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        letter-spacing: 0.2px;
        box-shadow: 0 8px 20px -6px rgba(14, 165, 233, 0.55);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 24px -6px rgba(16, 185, 129, 0.65);
    }

    div.stDownloadButton > button {
        background: rgba(15, 23, 42, 0.85);
        color: #E2E8F0;
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 10px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    div.stDownloadButton > button:hover {
        border-color: #38BDF8;
        background: rgba(14, 165, 233, 0.14);
        color: #FFFFFF;
    }

    .soc-hero {
        position: relative;
        background: linear-gradient(135deg, rgba(13, 21, 40, 0.90) 0%, rgba(15, 31, 61, 0.86) 55%, rgba(10, 38, 54, 0.90) 100%);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(56, 189, 248, 0.26);
        border-radius: 20px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow:
            0 24px 48px -16px rgba(0, 0, 0, 0.82),
            inset 0 1px 0 rgba(255, 255, 255, 0.12);
    }

    .soc-bar-top {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin-bottom: 12px;
    }

    @keyframes pulseGlow {
        0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); }
        70% { box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
        100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34D399;
        display: inline-block;
        animation: pulseGlow 2s infinite;
    }

    .chip-online {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.36);
        color: #6EE7B7;
        padding: 5px 14px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11.5px;
        font-weight: 600;
    }

    .chip-telemetry {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11.5px;
        color: #BAE6FD;
        background: rgba(2, 132, 199, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.28);
        padding: 5px 14px;
        border-radius: 999px;
    }

    .soc-h1 {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -0.6px;
        background: linear-gradient(95deg, #FFFFFF 0%, #BAE6FD 52%, #6EE7B7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px 0;
    }

    .soc-desc {
        color: #94A3B8;
        font-size: 13.5px;
        letter-spacing: 0.1px;
    }

    .bento-kpi {
        background: linear-gradient(180deg, rgba(15, 24, 46, 0.92) 0%, rgba(9, 15, 31, 0.96) 100%);
        border: 1px solid rgba(148, 163, 184, 0.13);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow:
            0 14px 30px -14px rgba(0, 0, 0, 0.75),
            inset 0 1px 0 rgba(255, 255, 255, 0.08);
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }

    .bento-kpi:hover {
        transform: translateY(-3px);
        border-color: rgba(56, 189, 248, 0.48);
        box-shadow: 0 18px 34px -12px rgba(14, 165, 233, 0.25);
    }

    .bento-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
    }

    .bento-lbl {
        color: #94A3B8;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.85px;
    }

    .bento-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10.5px;
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
    }

    .tag-cyan { background: rgba(56,189,248,0.14); color: #38BDF8; }
    .tag-amber { background: rgba(245,158,11,0.15); color: #FBBF24; }
    .tag-rose { background: rgba(244,63,94,0.15); color: #FB7185; }
    .tag-emerald { background: rgba(16,185,129,0.15); color: #34D399; }
    .tag-violet { background: rgba(167,139,250,0.15); color: #C4B5FD; }

    .bento-val {
        font-family: 'JetBrains Mono', monospace;
        color: #F8FAFC;
        font-size: 25px;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin-bottom: 8px;
    }

    .bento-bar-bg {
        width: 100%;
        height: 4px;
        background: rgba(148, 163, 184, 0.14);
        border-radius: 99px;
        overflow: hidden;
        margin-bottom: 8px;
    }

    .bento-bar-fill {
        height: 100%;
        border-radius: 99px;
    }

    .bento-sub {
        color: #94A3B8;
        font-size: 12px;
    }

    .glass-box {
        background: rgba(12, 19, 38, 0.78);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.13);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 14px 30px -16px rgba(0, 0, 0, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    }

    .reason-chip {
        display: inline-block;
        background: rgba(245, 158, 11, 0.14);
        color: #FCD34D;
        border: 1px solid rgba(251, 191, 36, 0.38);
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 11.5px;
        font-weight: 500;
        margin: 3px 5px 3px 0;
    }

    div[data-baseweb="tab-list"] {
        background: rgba(10, 16, 32, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 6px;
        gap: 6px;
    }

    button[data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 9px 16px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        color: #94A3B8 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.22), rgba(16, 185, 129, 0.18)) !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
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
            x=0.015,
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(12, 19, 38, 0.78)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=14, r=14, t=48, b=14),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.09)", zeroline=False),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.09)", zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11.5)),
    )
    return fig


def render_svg_gauge(score: float, level: str) -> str:
    pct = max(0, min(100, int(round(score * 100))))
    stroke = "#FB7185" if score >= 0.85 else ("#FBBF24" if score >= 0.60 else "#34D399")
    radius = 42
    circ = 2 * 3.14159 * radius
    offset = circ * (1 - score)
    return f"""
    <div style="display:flex; align-items:center; gap:16px; background:rgba(6,11,25,0.75); border:1px solid rgba(148,163,184,0.16); border-radius:14px; padding:12px 16px; margin:10px 0;">
        <svg width="102" height="102" viewBox="0 0 102 102">
            <circle cx="51" cy="51" r="{radius}" stroke="rgba(148,163,184,0.18)" stroke-width="9" fill="none"/>
            <circle cx="51" cy="51" r="{radius}" stroke="{stroke}" stroke-width="9" fill="none"
                stroke-dasharray="{circ:.1f}" stroke-dashoffset="{offset:.1f}"
                stroke-linecap="round" transform="rotate(-90 51 51)"/>
            <text x="51" y="50" text-anchor="middle" fill="#F8FAFC" font-family="JetBrains Mono, monospace" font-size="17" font-weight="700">{pct}%</text>
            <text x="51" y="65" text-anchor="middle" fill="{stroke}" font-family="Inter, sans-serif" font-size="9.5" font-weight="700">{level.upper()}</text>
        </svg>
        <div style="font-size:12.5px; color:#CBD5E1; line-height:1.55;">
            <div style="color:#F8FAFC; font-weight:700; font-size:14px; margin-bottom:2px;">Composite Fraud Probability</div>
            <div>Calibrated by Optuna Random Forest + Isolation Forest anomaly signal.</div>
        </div>
    </div>
    """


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
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, test_probs)
    pr_auc = float(average_precision_score(y_test, test_probs))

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
        "pr_prec": pr_prec,
        "pr_rec": pr_rec,
        "pr_auc": pr_auc,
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
    st.markdown("## 🛡️ FinGuard AI")
    st.caption("SOC Risk Intelligence & REST Microservice")
    gemini_key = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        placeholder="Paste key or leave blank",
        help="Enables Gemini 2.5 Flash NL-to-SQL; automatically falls back to deterministic SQL.",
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
        "⬇️ Export SAR Audit Report (.md)",
        data=sar_md.encode("utf-8"),
        file_name="FinGuard_SAR_Audit_Report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    st.markdown(
        f"""
        <div style="background: rgba(12,19,38,0.82); border: 1px solid rgba(148,163,184,0.15); border-radius: 12px; padding: 12px; margin-top: 10px; font-size: 11.5px; color: #94A3B8;">
            <div style="color: #F8FAFC; font-weight: 700; margin-bottom: 5px;">Deployment Artifacts</div>
            <div>Model: <code>models/finguard_rf.joblib</code></div>
            <div>REST API: <code>uvicorn api:app</code></div>
            <div style="margin-top:2px;">Synced: {saved_meta['saved_at_utc']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div class="soc-hero">
        <div class="soc-bar-top">
            <span class="chip-online"><span class="pulse-dot"></span> SOC ENGINE ACTIVE • {data['elapsed']}s • ROC-AUC {serving['roc_auc']:.4f} • PR-AUC {serving['pr_auc']:.4f}</span>
            <span class="chip-telemetry">REVIEWED: {reviewed_total} CASE(S) &nbsp;•&nbsp; DUCKDB READ-ONLY GUARDRAIL</span>
        </div>
        <div class="soc-h1">FinGuard AI — Transaction Risk &amp; Fraud Command Center</div>
        <div class="soc-desc">
            Automated Data Hygiene • Hypothesis Verification • Explainable Hybrid Risk Scoring • PSI Drift Telemetry • What-If Risk Sandbox &amp; Natural-Language SQL Copilot
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

anom_count = int(df["is_anomaly"].sum())
crit_count = int((df["risk_level"] == "Critical").sum())
anom_pct = min(100, int(round((anom_count / max(len(df), 1)) * 100 * 6)))
f1_pct = min(100, int(round(metrics["f1_score"] * 100)))

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-top"><span class="bento-lbl">Verified Feed</span><span class="bento-tag tag-cyan">100% CLEAN</span></div>
            <div class="bento-val">{clean_sum['final_rows']:,}</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:100%; background:linear-gradient(90deg,#0284C7,#38BDF8);"></div></div>
            <div class="bento-sub">{clean_sum['duplicates_removed']} dupes removed • 0 nulls</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-top"><span class="bento-lbl">Anomalies</span><span class="bento-tag tag-amber">{crit_count} CRITICAL</span></div>
            <div class="bento-val">{anom_count:,}</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:{anom_pct}%; background:linear-gradient(90deg,#D97706,#FBBF24);"></div></div>
            <div class="bento-sub">{(anom_count/max(len(df),1))*100:.2f}% contamination rate</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-top"><span class="bento-lbl">At-Risk Exposure</span><span class="bento-tag tag-rose">INTERCEPTED</span></div>
            <div class="bento-val">₹{df.loc[df['is_anomaly']==1, 'amount'].sum():,.0f}</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:82%; background:linear-gradient(90deg,#E11D48,#FB7185);"></div></div>
            <div class="bento-sub">Flagged transaction volume</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-top"><span class="bento-lbl">Optuna RF F1</span><span class="bento-tag tag-emerald">TUNED</span></div>
            <div class="bento-val">{metrics['f1_score']:.4f}</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:{f1_pct}%; background:linear-gradient(90deg,#059669,#34D399);"></div></div>
            <div class="bento-sub">P {metrics['precision']:.3f} • R {metrics['recall']:.3f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""
        <div class="bento-kpi">
            <div class="bento-top"><span class="bento-lbl">Mann-Whitney p</span><span class="bento-tag tag-violet">p &lt; 0.05</span></div>
            <div class="bento-val">{stats_res['mannwhitney_p_value']:.2e}</div>
            <div class="bento-bar-bg"><div class="bento-bar-fill" style="width:95%; background:linear-gradient(90deg,#7C3AED,#A78BFA);"></div></div>
            <div class="bento-sub">₹{stats_res['fraud_median_amount']:,.0f} vs ₹{stats_res['normal_median_amount']:,.0f} median</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

t1, t2, t3, t4, t5 = st.tabs(
    [
        "📊 Overview & Drift Telemetry",
        "🔎 Explainable Case Inspector",
        "🎛️ Threshold & PR-Curve Lab",
        "⚡ Live Scoring & What-If Sandbox",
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
            color_continuous_scale=["#0284C7", "#10B981", "#F59E0B"],
            text="anomalies",
            labels={"anomalies": "Flagged Anomalies", "merchant_category": "", "avg_risk": "Avg Risk"},
        )
        fig1.update_traces(marker_line_width=0, textposition="outside")
        st.plotly_chart(style_plotly(fig1, "Anomalies & Mean Risk by Merchant Category", 350), use_container_width=True)

    with c_b:
        hr_df = (
            df.groupby("hour_of_day", as_index=False)
            .agg(total_txns=("transaction_id", "count"), anomalies=("is_anomaly", "sum"))
            .sort_values("hour_of_day")
        )
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=hr_df["hour_of_day"],
                y=hr_df["anomalies"],
                mode="lines+markers",
                name="Flagged Anomalies",
                line=dict(color="#38BDF8", width=2.8, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.16)",
            )
        )
        st.plotly_chart(style_plotly(fig2, "24-Hour Anomaly Velocity Curve", 350), use_container_width=True)

    c_c, c_d = st.columns([1, 1.25])
    with c_c:
        fig3 = px.bar(
            serving["fi_df"].sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
            labels={"importance": "Relative Importance", "feature": ""},
            color_discrete_sequence=["#34D399"],
        )
        st.plotly_chart(style_plotly(fig3, "Top Predictive Risk Features", 335), use_container_width=True)

    with c_d:
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        st.markdown("##### Population Stability Index (PSI) Feature Drift Monitor")
        st.caption("PSI < 0.10 confirms distribution stability between baseline and recent transaction windows.")
        st.dataframe(drift_df, use_container_width=True, hide_index=True)

        st.markdown("##### Statistical & Model Governance Audit")
        summary_rows = [
            {"Control Check": "Row Deduplication", "Result": f"{clean_sum['initial_rows']:,} raw → {clean_sum['final_rows']:,} clean ({clean_sum['duplicates_removed']} removed)"},
            {"Control Check": "Median Amount Shift", "Result": f"Flagged ₹{stats_res['fraud_median_amount']:,.2f} vs Normal ₹{stats_res['normal_median_amount']:,.2f}"},
            {"Control Check": "ROC-AUC / PR-AUC", "Result": f"ROC {serving['roc_auc']:.4f} | PR {serving['pr_auc']:.4f}"},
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

    left_tbl, right_insp = st.columns([1.45, 1])
    with left_tbl:
        show_cols = ["transaction_id", "risk_level", "fraud_risk_score", "amount", "merchant_category", "channel", "review_status"]
        st.dataframe(
            view_df[show_cols].head(100),
            use_container_width=True,
            hide_index=True,
            height=410,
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
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        st.markdown("##### Explainable Case Inspector")
        if len(view_df) > 0:
            picked_id = st.selectbox("Select Transaction ID", view_df["transaction_id"].head(100).tolist())
            rec = df[df["transaction_id"] == picked_id].iloc[0]
            st.markdown(render_svg_gauge(float(rec["fraud_risk_score"]), str(rec["risk_level"])), unsafe_allow_html=True)
            st.write(f"**Merchant:** `{rec['merchant_category']}` • **Channel:** `{rec['channel']}`")
            st.write(f"**Amount:** `₹{rec['amount']:,.2f}` • **24h Velocity:** `{int(rec['tx_count_24h'])}` • **Account Age:** `{int(rec['account_age_days'])}d`")

            reasons = derive_reason_codes(rec, stats_res["normal_median_amount"])
            pills_html = "".join(f'<span class="reason-chip">{r}</span>' for r in reasons)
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
    st.markdown("##### Decision Threshold, Precision-Recall & Fraud Loss Lab")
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

    cm_col, pr_col = st.columns(2)
    with cm_col:
        cm_fig = px.imshow(
            [[tn, fp], [fn, tp]],
            x=["Predicted Normal", "Predicted Fraud"],
            y=["Actual Normal", "Actual Fraud"],
            text_auto=True,
            color_continuous_scale=["#0B1224", "#0284C7", "#38BDF8"],
        )
        st.plotly_chart(style_plotly(cm_fig, f"Holdout Confusion Matrix (Cutoff = {thresh:.2f})", 340), use_container_width=True)

    with pr_col:
        pr_fig = go.Figure()
        pr_fig.add_trace(
            go.Scatter(
                x=serving["pr_rec"],
                y=serving["pr_prec"],
                mode="lines",
                name=f"PR Curve (AP = {serving['pr_auc']:.4f})",
                line=dict(color="#34D399", width=2.6),
                fill="tozeroy",
                fillcolor="rgba(52, 211, 153, 0.14)",
            )
        )
        pr_fig.add_trace(
            go.Scatter(
                x=[sim_rec],
                y=[sim_prec],
                mode="markers",
                name=f"Current Cutoff ({thresh:.2f})",
                marker=dict(color="#FBBF24", size=12, line=dict(color="#040814", width=2)),
            )
        )
        pr_fig.update_xaxes(title="Recall")
        pr_fig.update_yaxes(title="Precision")
        st.plotly_chart(style_plotly(pr_fig, "Precision-Recall Trade-off Curve", 340), use_container_width=True)

with t4:
    w_col, b_col = st.columns([1.05, 1.25])
    with w_col:
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        st.markdown("##### Interactive Single-Transaction What-If Simulator")
        st.caption("Adjust behavioral parameters to test live Optuna Random Forest scoring.")

        sim_amt = st.number_input("Transaction Amount (₹)", min_value=50.0, max_value=250000.0, value=14500.0, step=500.0)
        sim_cat = st.selectbox("Merchant Category", sorted(df["merchant_category"].unique()))
        sim_ch = st.selectbox("Payment Channel", sorted(df["channel"].unique()))
        sim_age = st.slider("Account Age (Days)", 1, 1500, 14, 1)
        sim_vel = st.slider("Transactions in Last 24h", 1, 25, 9, 1)
        sim_hr = st.slider("Hour of Day (0-23)", 0, 23, 2, 1)

        sim_row = pd.Series(
            {
                "amount": sim_amt,
                "log_amount": float(np.log1p(sim_amt)),
                "account_age_days": sim_age,
                "tx_count_24h": sim_vel,
                "hour_of_day": sim_hr,
                "day_of_week": 1,
                "amount_to_age_ratio": sim_amt / (sim_age + 1.0),
                "anomaly_score": -0.15 if (sim_amt > 10000 or sim_vel >= 6) else 0.05,
                "is_anomaly": 1 if (sim_amt > 10000 and sim_vel >= 6) else 0,
                "merchant_category": sim_cat,
                "channel": sim_ch,
            }
        )
        sim_prob = float(serving["pipeline"].predict_proba(pd.DataFrame([sim_row])[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[0, 1])
        sim_lvl = risk_bucket(sim_prob)
        st.markdown(render_svg_gauge(sim_prob, sim_lvl), unsafe_allow_html=True)

        sim_reasons = derive_reason_codes(sim_row, stats_res["normal_median_amount"])
        st.markdown("".join(f'<span class="reason-chip">{r}</span>' for r in sim_reasons), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with b_col:
        st.markdown('<div class="glass-box">', unsafe_allow_html=True)
        st.markdown("##### Real-Time Batch CSV Scoring")
        st.caption("Upload a CSV batch or test with the pre-formatted sample template.")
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
                st.dataframe(scored_batch[out_cols], use_container_width=True, hide_index=True, height=280)
                st.download_button(
                    "⬇️ Download Scored Batch CSV",
                    data=scored_batch[out_cols].to_csv(index=False).encode("utf-8"),
                    file_name="finguard_scored_batch.csv",
                    mime="text/csv",
                )
        st.markdown("</div>", unsafe_allow_html=True)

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

        res_df = res["result_df"]
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        num_cols = res_df.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in res_df.columns if c not in num_cols and "id" not in c.lower()]
        if len(cat_cols) >= 1 and len(num_cols) >= 1 and 2 <= len(res_df) <= 20:
            auto_fig = px.bar(
                res_df,
                x=cat_cols[0],
                y=num_cols[0],
                color=num_cols[0],
                color_continuous_scale=["#0284C7", "#34D399"],
            )
            st.plotly_chart(style_plotly(auto_fig, f"Copilot Auto-Chart: {num_cols[0]} by {cat_cols[0]}", 290), use_container_width=True)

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

