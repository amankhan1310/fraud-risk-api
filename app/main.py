"""
Fintech Transaction Risk Scoring API
=====================================
Endpoints:
  POST /register       — Register a new user
  POST /login          — Login and get JWT token
  POST /score          — Score a transaction for fraud risk
  GET  /transactions   — Paginated transaction history
  GET  /export         — Download CSV for Power BI / Tableau
  GET  /model/info     — Model performance metrics
  GET  /health         — Health check
"""

import json
import io
import csv

from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.responses import StreamingResponse

from app.schemas import (
    TransactionInput,
    ScoreResponse,
    PaginatedTransactions,
    TransactionRecord,
    ModelInfo,
    UserCreate,
    UserLogin
)

from app.database import init_db, get_db
from app.model_loader import FraudModel

from app.security import (
    hash_password,
    verify_password,
    create_access_token
)

from app.dependencies import (
    get_current_user,
    admin_only
)

app = FastAPI(
    title="Fintech Transaction Risk Scoring API",
    description=(
        "REST API that scores financial transactions for fraud risk "
        "using a Random Forest model trained on credit card transaction data."
    ),
    version="1.0.0",
    contact={
        "name": "Aman Yahya Khan",
        "email": "amankhan10230@gmail.com"
    },
)


# =========================================================
# STARTUP
# =========================================================

@app.on_event("startup")
def startup():

    init_db()

    # load model once at startup
    FraudModel.get()


# =========================================================
# HEALTH
# =========================================================

@app.get("/health", tags=["System"])
def health():

    return {
        "status": "ok",
        "service": "fraud-risk-api"
    }


# =========================================================
# REGISTER
# =========================================================

@app.post("/register", tags=["Auth"])
def register(user: UserCreate):

    conn = get_db()

    hashed = hash_password(user.password)

    try:

        conn.execute(
            """
            INSERT INTO users
            (username, email, hashed_password)

            VALUES (?, ?, ?)
            """,
            (
                user.username,
                user.email,
                hashed
            )
        )

        conn.commit()

    except:

        raise HTTPException(
            status_code=400,
            detail="User already exists"
        )

    finally:

        conn.close()

    return {
        "message": "User registered successfully"
    }


# =========================================================
# LOGIN
# =========================================================

@app.post("/login", tags=["Auth"])
def login(user: UserLogin):

    conn = get_db()

    db_user = conn.execute(
        """
        SELECT * FROM users
        WHERE username = ?
        """,
        (user.username,)
    ).fetchone()

    conn.close()

    if not db_user:

        raise HTTPException(
            status_code=401,
            detail="Invalid username"
        )

    if not verify_password(
        user.password,
        db_user["hashed_password"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Wrong password"
        )

    token = create_access_token({
        "sub": db_user["username"],
        "role": db_user["role"]
    })

    return {
        "access_token": token,
        "token_type": "bearer"
    }


# =========================================================
# MODEL INFO
# =========================================================

@app.get(
    "/model/info",
    response_model=ModelInfo,
    tags=["System"]
)
def model_info():

    m = FraudModel.get()

    return ModelInfo(
        model_type="RandomForestClassifier",
        roc_auc=m.metrics["roc_auc"],
        accuracy=m.metrics["accuracy"],
        total_train_samples=m.metrics["total_train_samples"],
        status="loaded",
    )


# =========================================================
# SCORE TRANSACTION
# =========================================================

@app.post(
    "/score",
    response_model=ScoreResponse,
    tags=["Scoring"]
)
def score_transaction(txn: TransactionInput):

    model = FraudModel.get()

    data = txn.model_dump()

    risk_score, is_fraud, risk_level = model.predict(data)

    conn = get_db()

    cursor = conn.execute(
        """
        INSERT INTO transactions
        (
            amount,
            risk_score,
            is_fraud,
            risk_level,
            input_json
        )

        VALUES (?, ?, ?, ?, ?)
        """,
        (
            txn.Amount,
            risk_score,
            int(is_fraud),
            risk_level,
            json.dumps(data)
        )
    )

    txn_id = cursor.lastrowid

    conn.commit()

    conn.close()

    msg_map = {
        "LOW":
            "Transaction appears legitimate. No action required.",

        "MEDIUM":
            "Transaction flagged for review. Manual verification recommended.",

        "HIGH":
            "High fraud probability detected. Transaction blocked for investigation.",
    }

    return ScoreResponse(
        transaction_id=txn_id,
        risk_score=risk_score,
        is_fraud=is_fraud,
        risk_level=risk_level,
        amount=txn.Amount,
        message=msg_map[risk_level],
    )


# =========================================================
# TRANSACTION HISTORY
# =========================================================

@app.get(
    "/transactions",
    response_model=PaginatedTransactions,
    tags=["History"]
)
def get_transactions(

    user = Depends(get_current_user),

    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),

    risk_level: str = Query(None),
    is_fraud: bool = Query(None),

):

    conn = get_db()

    where = []
    params = []

    if risk_level:

        if risk_level.upper() not in (
            "LOW",
            "MEDIUM",
            "HIGH"
        ):

            raise HTTPException(
                status_code=400,
                detail="risk_level must be LOW, MEDIUM, or HIGH"
            )

        where.append("risk_level = ?")

        params.append(risk_level.upper())

    if is_fraud is not None:

        where.append("is_fraud = ?")

        params.append(int(is_fraud))

    clause = (
        "WHERE " + " AND ".join(where)
        if where else ""
    )

    total = conn.execute(
        f"SELECT COUNT(*) FROM transactions {clause}",
        params
    ).fetchone()[0]

    offset = (page - 1) * page_size

    rows = conn.execute(
        f"""
        SELECT
            id,
            scored_at,
            amount,
            risk_score,
            is_fraud,
            risk_level

        FROM transactions

        {clause}

        ORDER BY id DESC

        LIMIT ? OFFSET ?
        """,

        params + [page_size, offset]

    ).fetchall()

    conn.close()

    results = [

        TransactionRecord(
            id=r["id"],
            scored_at=r["scored_at"],
            amount=r["amount"],
            risk_score=r["risk_score"],
            is_fraud=bool(r["is_fraud"]),
            risk_level=r["risk_level"]
        )

        for r in rows
    ]

    return PaginatedTransactions(
        total=total,
        page=page,
        page_size=page_size,
        results=results
    )


# =========================================================
# EXPORT CSV
# =========================================================

@app.get(
    "/export",
    tags=["History"]
)
def export_csv(

    user = Depends(admin_only),

    risk_level: str = Query(None)

):

    conn = get_db()

    where = []
    params = []

    if risk_level:

        if risk_level.upper() not in (
            "LOW",
            "MEDIUM",
            "HIGH"
        ):

            raise HTTPException(
                status_code=400,
                detail="risk_level must be LOW, MEDIUM, or HIGH"
            )

        where.append("risk_level = ?")

        params.append(risk_level.upper())

    clause = (
        "WHERE " + " AND ".join(where)
        if where else ""
    )

    rows = conn.execute(
        f"""
        SELECT
            id,
            scored_at,
            amount,
            risk_score,
            is_fraud,
            risk_level

        FROM transactions

        {clause}

        ORDER BY id DESC
        """,

        params

    ).fetchall()

    conn.close()

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "id",
        "scored_at",
        "amount",
        "risk_score",
        "is_fraud",
        "risk_level"
    ])

    for r in rows:

        writer.writerow([
            r["id"],
            r["scored_at"],
            r["amount"],
            r["risk_score"],
            bool(r["is_fraud"]),
            r["risk_level"]
        ])

    output.seek(0)

    return StreamingResponse(

        iter([output.getvalue()]),

        media_type="text/csv",

        headers={
            "Content-Disposition":
                "attachment; filename=transactions.csv"
        }
    )