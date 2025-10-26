from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Flask app
app = Flask(__name__)

# Get model path from .env, default to "xg_model.pkl"
MODEL_PATH = os.getenv("MODEL_PATH", "xg_model.pkl")

# Check if the model file exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Make sure the file exists.")

# Load the trained XGBoost model
model = joblib.load(MODEL_PATH)

# Replace these with your actual feature names from training
FEATURE_COLUMNS = ['size_comp', 'revenue', 'co2e']

@app.route('/')
def home():
    return "ML API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data provided"}), 400

        # Convert input JSON to DataFrame
        input_df = pd.DataFrame([data])

        # Keep only the features the model expects
        input_df = input_df[FEATURE_COLUMNS]

        # Make prediction
        prediction = model.predict(input_df)

        # Convert numpy type to native Python type
        prediction_value = prediction[0].item() if hasattr(prediction[0], 'item') else float(prediction[0])

        return jsonify({"prediction": prediction_value})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    PORT = int(os.getenv("PORT", 5000))
    app.run(debug=True, host='0.0.0.0', port=PORT)
