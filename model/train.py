"""
Hr 1-2: Train fraud detection model.
Uses Random Forest with SMOTE-style class weighting to handle imbalance.
Saves model + scaler + feature list to /model/artifacts/
"""
import json, joblib, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score,
                             confusion_matrix)

ARTIFACTS = "model/artifacts"
os.makedirs(ARTIFACTS, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv("data/creditcard.csv")
print(f"  Rows: {len(df):,}  |  Fraud: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
X = df[FEATURES]
y = df["Class"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Random Forest (class_weight=balanced)...")
rf = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    max_depth=12
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\n=== Model Performance ===")
print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
print(f"ROC-AUC Score : {auc:.4f}")
print(f"Confusion Matrix:\n{cm}")

joblib.dump(rf, f"{ARTIFACTS}/model.pkl")
joblib.dump(scaler, f"{ARTIFACTS}/scaler.pkl")
with open(f"{ARTIFACTS}/features.json", "w") as f:
    json.dump(FEATURES, f)

metrics = {
    "roc_auc": round(auc, 4),
    "accuracy": round((y_pred == y_test).mean(), 4),
    "fraud_precision": round(cm[1][1] / (cm[0][1] + cm[1][1] + 1e-9), 4),
    "fraud_recall": round(cm[1][1] / (cm[1][0] + cm[1][1] + 1e-9), 4),
    "total_train_samples": len(X_train),
    "total_test_samples": len(X_test),
}
with open(f"{ARTIFACTS}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nArtifacts saved to {ARTIFACTS}/")
print("  model.pkl | scaler.pkl | features.json | metrics.json")
