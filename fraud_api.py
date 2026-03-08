from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI()

# Load trained model
model = joblib.load("fraud_model.pkl")


@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


@app.post("/predict")
def predict(data: dict):

    # Convert input to dataframe
    df = pd.DataFrame([data])

    # ----- Feature Engineering (same as training) -----

    df["amount_deviation"] = abs(df["Transaction_Amount"] - df["Transaction_Amount"].mean())

    df["distance_risk"] = (df["Transaction_Distance"] > 1000).astype(int)

    df["night_transaction"] = 0

    # -----------------------------------------------

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    result = "Fraud" if prediction == 1 else "Not Fraud"

    return {
        "prediction": result,
        "fraud_probability": float(probability)
    }