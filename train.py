import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("upi_transactions.csv")

le_app = LabelEncoder()
le_merchant = LabelEncoder()
le_city = LabelEncoder()

df["payment_app"] = le_app.fit_transform(df["payment_app"])
df["merchant_category"] = le_merchant.fit_transform(df["merchant_category"])
df["city"] = le_city.fit_transform(df["city"])

X = df[["amount_inr", "transaction_hour", "payment_app", "merchant_category", "city", "is_new_device"]]
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

artifacts = {
    "model": model,
    "le_app": le_app,
    "le_merchant": le_merchant,
    "le_city": le_city
}

with open("upi_fraud_model.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print("Model saved successfully as upi_fraud_model.pkl")
