from __future__ import annotations

from typing import Literal
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.ml_models import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.model_registry import load_model_bundle

app = FastAPI(
    title="FinGuard AI Risk Scoring API",
    description="Real-time transaction fraud risk scoring microservice backed by Optuna-tuned Random Forest.",
    version="2.0.0",
)


class TransactionRequest(BaseModel):
    transaction_id: str = Field(default="API_TXN_001")
    amount: float = Field(..., gt=0)
    merchant_category: str = Field(default="Electronics")
    channel: str = Field(default="Online")
    account_age_days: int = Field(..., ge=0)
    tx_count_24h: int = Field(..., ge=0)
    hour_of_day: int = Field(..., ge=0, le=23)


class RiskResponse(BaseModel):
    transaction_id: str
    fraud_risk_score: float
    risk_level: Literal["Low", "Medium", "High", "Critical"]
    triggered_signals: list[str]


def _classify(score: float) -> Literal["Low", "Medium", "High", "Critical"]:
    if score >= 0.85:
        return "Critical"
    if score >= 0.60:
        return "High"
    if score >= 0.30:
        return "Medium"
    return "Low"


@app.get("/health")
def health_check():
    bundle = load_model_bundle()
    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "saved_at_utc": bundle[1]["saved_at_utc"] if bundle else None,
    }


@app.post("/score", response_model=RiskResponse)
def score_transaction(tx: TransactionRequest):
    bundle = load_model_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model artifact not found. Run Streamlit or training pipeline first.")

    pipeline, meta = bundle
    median_amt = float(meta.get("stats_results", {}).get("normal_median_amount", 660.0))

    row = pd.DataFrame(
        [
            {
                "amount": tx.amount,
                "log_amount": float(np.log1p(tx.amount)),
                "account_age_days": tx.account_age_days,
                "tx_count_24h": tx.tx_count_24h,
                "hour_of_day": tx.hour_of_day,
                "amount_to_age_ratio": tx.amount / (tx.account_age_days + 1.0),
                "anomaly_score": 0.0,
                "merchant_category": tx.merchant_category,
                "channel": tx.channel,
            }
        ]
    )

    prob = float(pipeline.predict_proba(row[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[0, 1])
    signals = []
    if tx.amount >= median_amt * 3.0:
        signals.append(f"High Amount ({tx.amount / max(median_amt, 1):.1f}x median)")
    if tx.tx_count_24h >= 6:
        signals.append(f"Velocity Spike ({tx.tx_count_24h} txns/24h)")
    if tx.account_age_days <= 30:
        signals.append(f"New Account ({tx.account_age_days}d old)")
    if tx.hour_of_day in (0, 1, 2, 3, 4):
        signals.append(f"Off-Hours Window ({tx.hour_of_day:02d}:00)")
    if not signals:
        signals.append("Normal Behavioral Baseline")

    return RiskResponse(
        transaction_id=tx.transaction_id,
        fraud_risk_score=round(prob, 4),
        risk_level=_classify(prob),
        triggered_signals=signals,
    )
