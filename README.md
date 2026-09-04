# FraudGuard - AI-Powered Real-Time Financial Fraud Detection System

An ensemble machine learning system that scores financial transactions for fraud risk
in real time, engineered around the realities of fraud data: extreme class imbalance
and the need for high recall without drowning analysts in false positives.

**Tech Stack:** Python, scikit-learn, XGBoost, imbalanced-learn (SMOTE), Flask, SQLAlchemy, React.js, AWS-ready

## Features
- **Ensemble model** - averages Random Forest and XGBoost probability outputs for more stable predictions than either alone
- **Behavioral feature engineering** - derives `is_night`, `high_frequency`, `far_from_home` signals from raw transaction metadata
- **SMOTE oversampling** - corrects for a ~1.5% fraud rate in training data so the model doesn't just predict "legit" every time
- **Threshold tuning** - decision threshold tuned to favor recall (catching fraud) while keeping false positives manageable
- **REST API** for real-time scoring + a transaction log with running flag-rate stats
- **React dashboard** to submit test transactions and watch the flagged/legit feed update live

## Model Pipeline

The chart below is generated directly from a real run of `model/train.py` on this
repository's synthetic dataset (not a mockup):

![Model performance: ROC curve and confusion matrix](images/model_performance.png)

1. `model/train.py` generates realistic synthetic transaction data (amount, time of day, distance from home, device age, transaction frequency, merchant risk) and engineers derived features
2. Random Forest + XGBoost are trained on SMOTE-balanced data, then their probabilities are averaged
3. The combined probability is checked against a tuned threshold (0.35) to decide whether to flag a transaction
4. `app.py` loads the saved model and exposes it via a Flask REST API, logging every scored transaction to SQLite

## Screenshots

Add your own screenshots here once you run the app locally - for example,
the main dashboard view and one key interaction (e.g. a completed action or
a filled-in result). Save images under an `images/` folder and reference them
like: `![Dashboard](images/dashboard.png)`

## Getting Started

### Backend
```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python model/train.py # trains the model, prints precision/recall/ROC-AUC, saves fraud_model.pkl
python app.py
```
Server runs on `http://localhost:5000`

### Frontend
```bash
cd frontend
npm install
npm run dev
```
App runs on `http://localhost:5173`

## API Endpoints
| Method | Endpoint | Description |
|--------|-------------------------------|---------------------------------------------|
| POST | `/api/score-transaction` | Score a transaction, returns fraud probability + flag |
| GET | `/api/transactions` | Last 50 scored transactions |
| GET | `/api/stats` | Total scored + flag rate |

## Roadmap
- [ ] SHAP-based explainability per prediction ("why was this flagged?")
- [ ] Deploy on AWS Elastic Beanstalk with RDS for persistent transaction logs
- [ ] Streaming ingestion via Kafka for true real-time scoring

---
Built by **Anusha V** - [LinkedIn](https://www.linkedin.com/in/anushav20)
