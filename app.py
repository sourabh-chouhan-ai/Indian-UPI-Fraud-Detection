import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="UPI Fraud Detection", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("upi_transactions.csv")

    le_app = LabelEncoder()
    le_merchant = LabelEncoder()
    le_city = LabelEncoder()

    df["payment_app"] = le_app.fit_transform(df["payment_app"])
    df["merchant_category"] = le_merchant.fit_transform(df["merchant_category"])
    df["city"] = le_city.fit_transform(df["city"])

    X = df[["amount_inr", "transaction_hour", "payment_app", "merchant_category", "city", "is_new_device"]]
    y = df["is_fraud"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    return model, le_app, le_merchant, le_city

model, le_app, le_merchant, le_city = load_and_train_model()

st.title("🛡️ Indian UPI Transaction Fraud Detector")
st.write("Enter transaction details below to check whether a UPI payment is genuine or high-risk.")

st.sidebar.header("About Project")
st.sidebar.info(
    "This Machine Learning model analyzes Indian UPI transaction patterns "
    "(amount, time, app, merchant, city, and device status) using a Random Forest Classifier."
)
st.sidebar.write("**Developed by:** Sourabh Chouhan")

col1, col2 = st.columns(2)

with col1:
    amount_inr = st.number_input("Transaction Amount (₹)", min_value=1, max_value=200000, value=1500)
    payment_app = st.selectbox("UPI App", le_app.classes_)
    city = st.selectbox("City", le_city.classes_)

with col2:
    transaction_hour = st.slider("Transaction Hour (0 - 23)", min_value=0, max_value=23, value=14)
    merchant_category = st.selectbox("Merchant Category", le_merchant.classes_)
    device_option = st.selectbox("Is it a New/Unrecognized Device?", ["No", "Yes"])

is_new_device = 1 if device_option == "Yes" else 0

if st.button("Check Transaction Risk", type="primary"):
    app_encoded = le_app.transform([payment_app])[0]
    merchant_encoded = le_merchant.transform([merchant_category])[0]
    city_encoded = le_city.transform([city])[0]

    features = np.array([[amount_inr, transaction_hour, app_encoded, merchant_encoded, city_encoded, is_new_device]])
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1] * 100

    st.subheader("Analysis Result")
    if prediction == 1:
        st.error(f"🚨 High Fraud Risk Detected! (Fraud Probability: {probability:.1f}%)")
        st.warning("Recommended Action: Hold transaction and trigger OTP / bank verification.")
    else:
        st.success(f"✅ Genuine Transaction (Fraud Probability: {probability:.1f}%)")
