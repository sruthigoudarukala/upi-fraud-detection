import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

np.random.seed(42)
n = 3000

# LEGIT transactions - clearly normal behavior
legit = pd.DataFrame({
    "amount": np.random.randint(10, 5000, n),
    "transaction_hour": np.random.randint(8, 22, n),
    "is_new_device": np.zeros(n, dtype=int),
    "location_mismatch": np.zeros(n, dtype=int),
    "transaction_frequency": np.random.randint(1, 4, n),
    "receiver_age_days": np.random.randint(60, 365, n),
    "is_fraud": 0
})

# FRAUD transactions - clearly suspicious behavior
fraud = pd.DataFrame({
    "amount": np.random.randint(25000, 50000, n),
    "transaction_hour": np.random.randint(0, 4, n),
    "is_new_device": np.ones(n, dtype=int),
    "location_mismatch": np.ones(n, dtype=int),
    "transaction_frequency": np.random.randint(12, 20, n),
    "receiver_age_days": np.random.randint(1, 7, n),
    "is_fraud": 1
})

df = pd.concat([legit, fraud]).sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset:")
print(df["is_fraud"].value_counts())

X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\nModel Performance:")
print(classification_report(y_test, y_pred))

# Test prediction manually
test_fraud = np.array([[48000, 4, 1, 1, 19, 1]])
test_legit = np.array([[500, 10, 0, 0, 2, 180]])

print("\nManual Test - Fraud transaction:")
print(model.predict_proba(test_fraud))

print("Manual Test - Legit transaction:")
print(model.predict_proba(test_legit))

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model saved!")