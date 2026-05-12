# Fintech Transaction Risk Scoring API

A production-style REST API that scores financial transactions for fraud risk in real time, using a Random Forest classifier trained on credit card transaction data.

Built with **FastAPI · scikit-learn · SQLite · pytest** — deployed with a single command.

---

## Problem Statement

Financial institutions process millions of transactions daily. Manually reviewing each one for fraud is impossible. This API automates risk scoring by running each transaction through a trained ML model and returning a risk score, fraud flag, and risk level — enabling downstream systems to block, flag, or approve transactions programmatically.

---

## Architecture

```
Client (Postman / Frontend / Fiserv System)
        │
        ▼
  FastAPI Application
  ┌─────────────────────────────────────┐
  │  POST /score    ──► ML Model        │
  │  GET  /transactions ──► SQLite DB   │
  │  GET  /export   ──► CSV Stream      │
  │  GET  /model/info ──► Metrics JSON  │
  └─────────────────────────────────────┘
        │                    │
   RandomForest           SQLite
   + StandardScaler       transactions.db
   (joblib artifacts)
```

---

## Model Performance

| Metric | Score |
|--------|-------|
| ROC-AUC | **0.9917** |
| Accuracy | 0.99 |
| Training samples | 8,000 |

Trained on synthetic data matching the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) schema (V1–V28 PCA features, Amount, Time).

---

## API Endpoints

### `POST /score`
Score a single transaction for fraud risk.

**Request:**
```json
{
  "V1": -1.35, "V2": -0.07, "...(V3-V28)": 0.0,
  "Amount": 149.62,
  "Time": 3600.0
}
```

**Response:**
```json
{
  "transaction_id": 1,
  "risk_score": 0.0821,
  "is_fraud": false,
  "risk_level": "LOW",
  "amount": 149.62,
  "message": "Transaction appears legitimate. No action required."
}
```

---

### `GET /transactions`
Paginated transaction history with optional filters.

```
GET /transactions?page=1&page_size=10&risk_level=HIGH&is_fraud=true
```

---

### `GET /export`
Download transaction history as CSV — ready for **Power BI** or **Tableau**.

```
GET /export?risk_level=HIGH
```

---

### `GET /model/info`
Returns live model performance metrics.

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/amankhan1310/fraud-risk-api
cd fraud-risk-api
pip install -r requirements.txt

# 2. Train the model (or use pre-trained artifacts)
python3 model/generate_data.py
python3 model/train.py

# 3. Run the API
uvicorn app.main:app --reload

# 4. Open Swagger docs
# http://127.0.0.1:8000/docs
```

---

## Running Tests

```bash
pytest tests/ -v
```

**Result: 25 passed in ~2s**

Tests cover:
- Valid and invalid inputs for all 3 endpoints
- Missing fields and edge cases (negative amount, zero amount)
- Pagination boundary conditions
- Filter validation (invalid risk_level)
- CSV export format and content

---

## Project Structure

```
fraud-risk-api/
├── app/
│   ├── main.py           # FastAPI app + all endpoints
│   ├── schemas.py        # Pydantic request/response models
│   ├── database.py       # SQLite setup
│   └── model_loader.py   # ML model singleton
├── model/
│   ├── train.py          # Model training script
│   ├── generate_data.py  # Dataset generation
│   └── artifacts/        # Saved model, scaler, metrics
├── tests/
│   └── test_api.py       # 25 pytest test cases
├── postman_collection.json
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| API Framework | FastAPI |
| ML Model | scikit-learn RandomForestClassifier |
| Data Processing | Pandas, NumPy |
| Model Persistence | joblib |
| Database | SQLite |
| Testing | pytest, httpx |
| API Testing | Postman |
| BI Export | CSV (Power BI / Tableau ready) |

---

## Author

**Aman Yahya Khan**  
AI & ML Engineer  
[LinkedIn](https://linkedin.com/in/aman-khan-40804a283) · [GitHub](https://github.com/amankhan1310)
