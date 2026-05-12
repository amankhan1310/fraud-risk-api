"""
Hr 5-6: Full pytest test suite
Tests: valid input, missing fields, edge cases, filters, export
"""
import pytest, json, os
from fastapi.testclient import TestClient

os.environ["DB_PATH"] = "/tmp/test_transactions.db"

from app.main import app
from app.database import init_db

@pytest.fixture(autouse=True)
def fresh_db():
    if os.path.exists("/tmp/test_transactions.db"):
        os.remove("/tmp/test_transactions.db")
    init_db()
    yield
    if os.path.exists("/tmp/test_transactions.db"):
        os.remove("/tmp/test_transactions.db")

client = TestClient(app)

def legit_payload(amount=50.0):
    return {f"V{i}": 0.0 for i in range(1, 29)} | {"Amount": amount, "Time": 1000.0}

def fraud_payload():
    p = {f"V{i}": float(i * 0.5) for i in range(1, 29)}
    p.update({"V1": -5.0, "V3": -8.0, "V14": -10.0, "Amount": 2500.0, "Time": 50000.0})
    return p

# ── Health ────────────────────────────────────────────────────────────────────
class TestHealth:
    def test_health_returns_ok(self):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

# ── Model info ────────────────────────────────────────────────────────────────
class TestModelInfo:
    def test_model_info_returns_metrics(self):
        r = client.get("/model/info")
        assert r.status_code == 200
        data = r.json()
        assert "roc_auc" in data
        assert data["roc_auc"] > 0.7
        assert data["status"] == "loaded"

# ── POST /score ───────────────────────────────────────────────────────────────
class TestScore:
    def test_valid_legit_transaction(self):
        r = client.post("/score", json=legit_payload(50.0))
        assert r.status_code == 200
        body = r.json()
        assert "risk_score" in body
        assert "is_fraud" in body
        assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH")
        assert body["amount"] == 50.0
        assert body["transaction_id"] >= 1

    def test_valid_high_amount_transaction(self):
        r = client.post("/score", json=legit_payload(9999.99))
        assert r.status_code == 200
        assert r.json()["amount"] == 9999.99

    def test_zero_amount_allowed(self):
        r = client.post("/score", json=legit_payload(0.0))
        assert r.status_code == 200

    def test_negative_amount_rejected(self):
        payload = legit_payload(-10.0)
        r = client.post("/score", json=payload)
        assert r.status_code == 422

    def test_missing_amount_rejected(self):
        payload = {f"V{i}": 0.0 for i in range(1, 29)}
        payload["Time"] = 100.0
        r = client.post("/score", json=payload)
        assert r.status_code == 422

    def test_missing_v_feature_rejected(self):
        payload = legit_payload()
        del payload["V14"]
        r = client.post("/score", json=payload)
        assert r.status_code == 422

    def test_missing_time_rejected(self):
        payload = {f"V{i}": 0.0 for i in range(1, 29)}
        payload["Amount"] = 100.0
        r = client.post("/score", json=payload)
        assert r.status_code == 422

    def test_response_has_message(self):
        r = client.post("/score", json=legit_payload())
        assert "message" in r.json()
        assert len(r.json()["message"]) > 0

    def test_risk_score_between_0_and_1(self):
        r = client.post("/score", json=legit_payload())
        score = r.json()["risk_score"]
        assert 0.0 <= score <= 1.0

    def test_sequential_ids(self):
        id1 = client.post("/score", json=legit_payload()).json()["transaction_id"]
        id2 = client.post("/score", json=legit_payload()).json()["transaction_id"]
        assert id2 == id1 + 1

# ── GET /transactions ─────────────────────────────────────────────────────────
class TestTransactions:
    def _seed(self, n=5):
        for _ in range(n):
            client.post("/score", json=legit_payload())

    def test_empty_returns_zero_total(self):
        r = client.get("/transactions")
        assert r.status_code == 200
        assert r.json()["total"] == 0

    def test_pagination_total_correct(self):
        self._seed(7)
        r = client.get("/transactions?page=1&page_size=5")
        body = r.json()
        assert body["total"] == 7
        assert len(body["results"]) == 5

    def test_page_2_returns_remainder(self):
        self._seed(7)
        r = client.get("/transactions?page=2&page_size=5")
        assert len(r.json()["results"]) == 2

    def test_filter_by_risk_level(self):
        self._seed(5)
        r = client.get("/transactions?risk_level=LOW")
        assert r.status_code == 200
        for rec in r.json()["results"]:
            assert rec["risk_level"] == "LOW"

    def test_invalid_risk_level_rejected(self):
        r = client.get("/transactions?risk_level=EXTREME")
        assert r.status_code == 400

    def test_invalid_page_rejected(self):
        r = client.get("/transactions?page=0")
        assert r.status_code == 422

    def test_page_size_over_100_rejected(self):
        r = client.get("/transactions?page_size=200")
        assert r.status_code == 422

    def test_record_fields_present(self):
        self._seed(1)
        rec = client.get("/transactions").json()["results"][0]
        for field in ("id", "scored_at", "amount", "risk_score", "is_fraud", "risk_level"):
            assert field in rec

# ── GET /export ───────────────────────────────────────────────────────────────
class TestExport:
    def test_export_returns_csv(self):
        client.post("/score", json=legit_payload(123.45))
        r = client.get("/export")
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]

    def test_export_has_header_row(self):
        r = client.get("/export")
        lines = r.text.strip().splitlines()
        assert lines[0] == "id,scored_at,amount,risk_score,is_fraud,risk_level"

    def test_export_contains_scored_transactions(self):
        client.post("/score", json=legit_payload(77.77))
        r = client.get("/export")
        assert "77.77" in r.text

    def test_export_invalid_risk_filter_rejected(self):
        r = client.get("/export?risk_level=BAD")
        assert r.status_code == 400

    def test_export_empty_when_no_transactions(self):
        r = client.get("/export")
        lines = r.text.strip().splitlines()
        assert len(lines) == 1  # only header
