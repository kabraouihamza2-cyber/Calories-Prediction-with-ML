from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Charger le modèle et le scaler
model  = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
  return send_from_directory(".", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Récupérer les features
        duration  = data["Duration"]
        pulse     = data["Pulse"]
        maxpulse  = data["Maxpulse"]
        intensity = pulse / maxpulse  # ← calculée automatiquement

        # Créer le tableau de features
        features = np.array([[duration, pulse, maxpulse, intensity]])

        # Scaler les données
        features_scaled = scaler.transform(features)

        # Prédire
        prediction = model.predict(features_scaled)

        return jsonify({
            "status"            : "success",
            "predicted_calories": round(float(prediction[0]), 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
