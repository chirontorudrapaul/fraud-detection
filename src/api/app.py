from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}

@app.post("/predict")
def predict(data: list):
    arr = np.array(data).reshape(1, -1)
    prediction = model.predict(arr)[0]
    return {"prediction": int(prediction)}