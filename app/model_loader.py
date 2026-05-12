import joblib, json, numpy as np
from pathlib import Path

ARTIFACTS = Path("model/artifacts")

class FraudModel:
    _instance = None

    def __init__(self):
        self.model   = joblib.load(ARTIFACTS / "model.pkl")
        self.scaler  = joblib.load(ARTIFACTS / "scaler.pkl")
        with open(ARTIFACTS / "features.json") as f:
            self.features = json.load(f)
        with open(ARTIFACTS / "metrics.json") as f:
            self.metrics = json.load(f)

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def predict(self, data: dict) -> tuple[float, bool, str]:
        X = np.array([[data[f] for f in self.features]])
        X_scaled = self.scaler.transform(X)
        prob = float(self.model.predict_proba(X_scaled)[0][1])
        is_fraud = prob >= 0.5
        if prob < 0.3:
            level = "LOW"
        elif prob < 0.6:
            level = "MEDIUM"
        else:
            level = "HIGH"
        return round(prob, 4), is_fraud, level
