import joblib
import numpy as np
import requests
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from dotenv import load_dotenv
import os


load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")



API_URL = "https://api.carbonmonitor.org/v1/emissions"  
params = {
    "start_date": "2020-01-01",
    "end_date": "2025-01-01",
    "location": "India",  
    "sectors": ["energy", "transportation", "waste"]  
}

response = requests.get(API_URL, params=params)
data = response.json()


X = []
y = []

for entry in data:
    X.append([
        entry["energy_usage"], 
        entry["transport_emission"],  
        entry["waste_emission"]  
    ])
    y.append(entry["carbon_emission"])  

X = np.array(X)
y = np.array(y)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)


# ------------------------------
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"✅ Model trained. Test MSE: {mse:.2f}")


joblib.dump(model, MODEL_PATH)
print(f"✅ Model saved to {MODEL_PATH}")
