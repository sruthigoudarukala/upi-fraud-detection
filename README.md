# 🚨 UPI Fraud Detection API

A Machine Learning API that detects fraudulent UPI transactions in real-time.

## 🛠️ Tech Stack
- Python
- Scikit-learn (Random Forest)
- Flask REST API
- Postman for Testing

## 📊 Model Performance
- Accuracy: 100%
- Fraud Detection: 100%
- Legit Detection: 100%

## 🔌 API Endpoints

### Health Check
GET /
### Predict
POST /predict

## 📦 Features Used
- Transaction Amount
- Transaction Hour
- Is New Device
- Location Mismatch
- Transaction Frequency
- Receiver Account Age (days)

## 🚀 How to Run
1. Clone the repo
2. Install dependencies: pip install flask scikit-learn numpy pandas
3. Train model: python model/train.py
4. Start API: python app.py
5. Test on Postman at http://127.0.0.1:5000# UPI Fraud Detection API 
