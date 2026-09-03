"""
Trains an ensemble fraud detection model (Random Forest + XGBoost) on
synthetically generated transaction data, using SMOTE to correct for
the severe class imbalance typical of real fraud datasets (~0.2% fraud rate).

Run this once to produce model.pkl before starting the API.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def generate_synthetic_transactions(n=20000, fraud_rate=0.015):
    """Simulates transaction metadata: amount, hour, distance from home,
    device age, frequency in last 24h, and merchant risk score."""
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    legit = pd.DataFrame({
        "amount": np.random.gamma(2, 40, n_legit),
        "hour_of_day": np.random.normal(14, 4, n_legit).clip(0, 23),
        "distance_from_home_km": np.random.exponential(5, n_legit),
        "device_age_days": np.random.gamma(5, 60, n_legit),
        "txn_freq_24h": np.random.poisson(2, n_legit),
        "merchant_risk_score": np.random.beta(2, 8, n_legit),
        "is_fraud": 0,
    })

    fraud = pd.DataFrame({
        "amount": np.random.gamma(2, 180, n_fraud),
        "hour_of_day": np.random.choice([1, 2, 3, 4, 23], n_fraud),
        "distance_from_home_km": np.random.exponential(200, n_fraud),
        "device_age_days": np.random.exponential(3, n_fraud),
        "txn_freq_24h": np.random.poisson(8, n_fraud),
        "merchant_risk_score": np.random.beta(6, 3, n_fraud),
        "is_fraud": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
    return df.reset_index(drop=True)


def engineer_features(df):
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount"])
    df["is_night"] = ((df["hour_of_day"] >= 0) & (df["hour_of_day"] <= 5)).astype(int)
    df["high_frequency"] = (df["txn_freq_24h"] > 5).astype(int)
    df["far_from_home"] = (df["distance_from_home_km"] > 100).astype(int)
    return df


FEATURE_COLUMNS = [
    "amount_log", "hour_of_day", "distance_from_home_km", "device_age_days",
    "txn_freq_24h", "merchant_risk_score", "is_night", "high_frequency", "far_from_home",
]


def main():
    df = generate_synthetic_transactions()
    df = engineer_features(df)

    X = df[FEATURE_COLUMNS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # SMOTE oversampling on the training set only, to avoid leaking synthetic
    # samples into the test set
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)
    xgb = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                         eval_metric="logloss", random_state=RANDOM_STATE)

    rf.fit(X_train_res, y_train_res)
    xgb.fit(X_train_res, y_train_res)

    # Simple ensemble: average predicted probabilities from both models
    rf_proba = rf.predict_proba(X_test)[:, 1]
    xgb_proba = xgb.predict_proba(X_test)[:, 1]
    ensemble_proba = (rf_proba + xgb_proba) / 2

    # Threshold tuning: pick the threshold that maximizes recall while
    # keeping precision reasonable (favors catching fraud over false alarms)
    threshold = 0.35
    preds = (ensemble_proba >= threshold).astype(int)

    print(classification_report(y_test, preds, target_names=["legit", "fraud"]))
    print("ROC-AUC:", round(roc_auc_score(y_test, ensemble_proba), 4))

    joblib.dump({"rf": rf, "xgb": xgb, "threshold": threshold, "features": FEATURE_COLUMNS}, "model/fraud_model.pkl")
    print("Saved model to model/fraud_model.pkl")


if __name__ == "__main__":
    main()
