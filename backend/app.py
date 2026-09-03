"""
FraudGuard - AI-Powered Real-Time Financial Fraud Detection System
Flask REST API that scores incoming transactions using an ensemble of
Random Forest + XGBoost models, and logs every transaction + alert to SQLite.
"""
import os
import joblib
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy

from model.train import engineer_features, FEATURE_COLUMNS
import pandas as pd

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///fraudguard.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)
CORS(app)

MODEL_PATH = os.path.join("model", "fraud_model.pkl")
_model_bundle = None


def get_model():
    global _model_bundle
    if _model_bundle is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model not found. Run `python model/train.py` first.")
        _model_bundle = joblib.load(MODEL_PATH)
    return _model_bundle


class TransactionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    amount = db.Column(db.Float)
    hour_of_day = db.Column(db.Float)
    distance_from_home_km = db.Column(db.Float)
    device_age_days = db.Column(db.Float)
    txn_freq_24h = db.Column(db.Integer)
    merchant_risk_score = db.Column(db.Float)
    fraud_probability = db.Column(db.Float)
    flagged = db.Column(db.Boolean)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id, "amount": self.amount, "hour_of_day": self.hour_of_day,
            "distance_from_home_km": self.distance_from_home_km,
            "device_age_days": self.device_age_days, "txn_freq_24h": self.txn_freq_24h,
            "merchant_risk_score": self.merchant_risk_score,
            "fraud_probability": round(self.fraud_probability, 4),
            "flagged": self.flagged,
            "created_at": self.created_at.isoformat(),
        }


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/score-transaction", methods=["POST"])
def score_transaction():
    data = request.get_json()
    required = ["amount", "hour_of_day", "distance_from_home_km", "device_age_days",
                "txn_freq_24h", "merchant_risk_score"]
    if not all(k in data for k in required):
        return jsonify({"error": f"Missing fields. Required: {required}"}), 400

    bundle = get_model()
    raw_df = pd.DataFrame([{k: data[k] for k in required}])
    features_df = engineer_features(raw_df)[FEATURE_COLUMNS]

    rf_proba = bundle["rf"].predict_proba(features_df)[:, 1][0]
    xgb_proba = bundle["xgb"].predict_proba(features_df)[:, 1][0]
    ensemble_proba = float((rf_proba + xgb_proba) / 2)
    flagged = ensemble_proba >= bundle["threshold"]

    log = TransactionLog(
        amount=data["amount"], hour_of_day=data["hour_of_day"],
        distance_from_home_km=data["distance_from_home_km"],
        device_age_days=data["device_age_days"], txn_freq_24h=data["txn_freq_24h"],
        merchant_risk_score=data["merchant_risk_score"],
        fraud_probability=ensemble_proba, flagged=bool(flagged),
    )
    db.session.add(log)
    db.session.commit()

    return jsonify({
        "fraud_probability": round(ensemble_proba, 4),
        "flagged": bool(flagged),
        "risk_level": "high" if ensemble_proba >= 0.7 else "medium" if ensemble_proba >= 0.35 else "low",
        "transaction_id": log.id,
    })


@app.route("/api/transactions", methods=["GET"])
def list_transactions():
    logs = TransactionLog.query.order_by(TransactionLog.created_at.desc()).limit(50).all()
    return jsonify([l.to_dict() for l in logs])


@app.route("/api/stats", methods=["GET"])
def stats():
    total = TransactionLog.query.count()
    flagged = TransactionLog.query.filter_by(flagged=True).count()
    return jsonify({
        "total_transactions": total,
        "flagged_count": flagged,
        "flagged_rate": round(flagged / total, 4) if total else 0,
    })


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)
