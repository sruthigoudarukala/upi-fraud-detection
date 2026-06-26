from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load the saved model
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

# Route 1: Health check
@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "UPI Fraud Detection API is running ✅"})

# Route 2: Predict fraud
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = [
            data["amount"],
            data["transaction_hour"],
            data["is_new_device"],
            data["location_mismatch"],
            data["transaction_frequency"],
            data["receiver_age_days"]
        ]

        features = np.array(features).reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0].tolist()

        result = "🚨 FRAUD" if prediction == 1 else "✅ LEGIT"

        return jsonify({
            "prediction": result,
            "fraud_probability": round(probability[1] * 100, 2),
            "legit_probability": round(probability[0] * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)