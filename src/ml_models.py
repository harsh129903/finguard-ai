from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "account_age_days",
    "tx_count_24h",
    "hour_of_day",
    "day_of_week",
    "amount_to_age_ratio",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel"]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def run_isolation_forest(df: pd.DataFrame, contamination: float = 0.04, random_state: int = 42) -> pd.DataFrame:
    scored = df.copy()
    X_num = StandardScaler().fit_transform(scored[NUMERIC_FEATURES])
    iso = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    preds = iso.fit_predict(X_num)  # -1 = anomaly, 1 = normal
    # Higher score = more anomalous
    scored["anomaly_score"] = np.round(-iso.decision_function(X_num), 4)
    scored["is_anomaly"] = (preds == -1).astype(int)
    return scored


def train_and_evaluate_classifier(
    df: pd.DataFrame,
    n_trials: int = 12,
    random_state: int = 42,
) -> dict[str, Any]:
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[features]
    y = df["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 240),
            "max_depth": trial.suggest_int("max_depth", 4, 18),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
        }
        clf = Pipeline(
            steps=[
                ("prep", _build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                        **params,
                    ),
                ),
            ]
        )
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        return float(f1_score(y_test, preds, zero_division=0))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_model = Pipeline(
        steps=[
            ("prep", _build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                    **best_params,
                ),
            ),
        ]
    )
    best_model.fit(X_train, y_train)

    test_preds = best_model.predict(X_test)
    metrics = {
        "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "best_params": best_params,
        "test_rows": int(len(X_test)),
    }

    scored_all = df.copy()
    scored_all["fraud_risk_score"] = np.round(best_model.predict_proba(X)[:, 1], 4)
    return {
        "scored_df": scored_all,
        "metrics": metrics,
    }


if __name__ == "__main__":
    from data_pipeline import load_and_prepare

    prep = load_and_prepare()
    iso_df = run_isolation_forest(prep["cleaned_df"])
    ml_out = train_and_evaluate_classifier(iso_df, n_trials=10)
    print("ML METRICS:", ml_out["metrics"])
    print("ANOMALIES FLAGGED:", int(ml_out["scored_df"]["is_anomaly"].sum()))