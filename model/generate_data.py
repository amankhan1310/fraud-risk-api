"""
Generates a synthetic dataset matching the Kaggle Credit Card Fraud Detection
structure: 28 PCA features (V1-V28), Amount, Time, Class (0=legit, 1=fraud).
Real dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 10000
FRAUD_RATE = 0.017  # mirrors real dataset ~1.7%

n_fraud = int(N * FRAUD_RATE)
n_legit = N - n_fraud

def make_transactions(n, is_fraud):
    rows = {}
    rows["Time"] = np.random.uniform(0, 172800, n)
    for i in range(1, 29):
        mean = np.random.uniform(-2, 2) if is_fraud else 0
        rows[f"V{i}"] = np.random.normal(mean, 1.5, n)
    rows["Amount"] = (
        np.random.exponential(50, n) if is_fraud
        else np.random.exponential(88, n)
    )
    rows["Class"] = int(is_fraud)
    return pd.DataFrame(rows)

df = pd.concat([make_transactions(n_legit, False),
                make_transactions(n_fraud, True)], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/creditcard.csv", index=False)
print(f"Dataset saved: {len(df)} rows, {df['Class'].sum()} fraud cases")
