# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import torch
import numpy as np
from model import SimpleANN

SCALER_PATH = "scaler.pkl"
MODEL_PATH = "model.pth"

app = FastAPI(title="Claim Predictor (PyTorch)")

class ClaimRequest(BaseModel):
    age: int
    annual_income: float
    health_score: int
    number_of_dependents: int
    is_smoker: int

@app.on_event("startup")
def load_model():
    global model, scaler, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = joblib.load(SCALER_PATH)
    # input dim = number of features (5)
    model = SimpleANN(input_dim=5)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

@app.post("/predict")
def predict(payload: ClaimRequest):
    arr = np.array([[payload.age, payload.annual_income, payload.health_score, payload.number_of_dependents, payload.is_smoker]])
    X_scaled = scaler.transform(arr)
    x_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(x_tensor)
        prob = torch.sigmoid(logits).cpu().item()
    return {"probability_is_claim": prob, "predicted_label": int(prob >= 0.5)}
