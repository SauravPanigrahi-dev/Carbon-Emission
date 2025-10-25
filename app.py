from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
import logging
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv


load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Features(BaseModel):
    energy_usage: float
    transport_emission: float
    waste_emission: float


# Initialize FastAPI app

app = FastAPI(title="Carbon Emission Prediction API")

# Allow calls from frontend/backend (CORS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load model

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ {MODEL_PATH} not found. Please run train_model.py first.")

model = joblib.load(MODEL_PATH)
logger.info(f"Model loaded from {MODEL_PATH}")

# ------------------------------
# Routes
# ------------------------------
@app.get("/")
def home():
    return {"message": "Carbon Emission Predictor API is running."}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/model-info")
def model_info():
    return {
        "model": "Carbon Emission Predictor",
        "version": "1.0",
        "framework": "scikit-learn",
    }

@app.post("/predict")
def predict(features: Features):
    try:
        X = np.array([[features.energy_usage, features.transport_emission, features.waste_emission]])
        prediction = model.predict(X)[0]
        return {"carbon_emission": round(float(prediction), 2)}
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")
