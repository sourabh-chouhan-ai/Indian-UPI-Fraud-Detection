# Indian UPI Transaction Fraud Detection System

A Machine Learning web application designed to detect fraudulent UPI transactions across Indian payment platforms (**GPay**, **PhonePe**, **Paytm**) based on transaction behavior, timing, location, and device status.

## Project Overview
With the rapid growth of digital payments in India, detecting suspicious UPI activity in real time is critical. This project uses a **Random Forest Classifier** trained on Indian transaction parameters (INR amounts, tier-1/tier-2 cities, merchant categories, and night-time anomalies) to flag high-risk transactions.

## Tech Stack
- **Language:** Python
- **Data Handling:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`RandomForestClassifier`, `LabelEncoder`)
- **Web Interface:** Streamlit
- **Model Serialization:** Pickle

## Project Structure
- `upi_transactions.csv` — Dataset containing Indian UPI transaction records
- `train.py` — Data preprocessing, model training, and artifact serialization script
- `upi_fraud_model.pkl` — Saved Random Forest model and label encoders
- `app.py` — Interactive Streamlit web application for real-time fraud prediction
- `requirements.txt` — Python dependencies required to run the project

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/sourabh-chouhan-ai/Indian-UPI-Fraud-Detection
   ```
2. Install required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit web app:
   ```bash
   streamlit run app.py
   ```
