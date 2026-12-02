# Architecture

This document explains how FraudGuard is put together. The [README](../README.md) gives the overview.

## 1. Goals

- Deal with class imbalance properly.
- Prefer recall while keeping false positives manageable.
- Keep training and serving separate.

## 2. Modules

```
fraudguard-detection/
├── backend/
│   ├── model/
│   │   └── train.py              # Data generation, SMOTE, ensemble, evaluation
│   ├── app.py                    # Flask API and SQLite logging
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── App.jsx               # Scoring form and live feed
    │   ├── index.css
    │   └── main.jsx
    ├── index.html
    ├── package.json
    └── vite.config.js
```

## 3. Flow

```mermaid
flowchart LR
    D[Synthetic transactions<br/>train.py] --> FE[Feature engineering]
    FE --> SM[SMOTE balancing]
    SM --> RF[Random Forest]
    SM --> XG[XGBoost]
    RF --> AVG[Average probability]
    XG --> AVG
    AVG --> TH{Above 0.35?}
    TH -->|yes| FL([Flagged])
    TH -->|no| OK([Legit])
    FL --> DB[(SQLite log)]
    OK --> DB
```

1. `model/train.py` generates synthetic transaction data (amount, time of day, distance from home, device age, transaction frequency, merchant risk) and engineers the behavioural features.
2. Random Forest and XGBoost are trained on SMOTE-balanced data and their probabilities are averaged.
3. The combined probability is compared with the tuned threshold (0.35) to decide whether to flag the transaction.
4. `app.py` loads the saved model, exposes it through a Flask REST API and logs every scored transaction to SQLite.

## 4. Design notes

- Averaging two tree ensembles gives smoother probabilities than either alone.
- SMOTE is applied to the training split only.

## 5. Known limitations

- Metrics come from synthetic data and do not transfer to real traffic.
- No explainability yet.
- Single-process SQLite log.
