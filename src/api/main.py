from fastapi import FastAPI
from pathlib import Path
import joblib
import pandas as pd

from src.api.schemas import SessionInput

app = FastAPI(
    title="E-Commerce Purchase Intent API",
    description="Predict customer purchase intention",
    version="1.0"
)




BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "best_purchase_model.pkl"

model = joblib.load(MODEL_PATH)
THRESHOLD = 0.5


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(data: SessionInput):

    input_df = pd.DataFrame([data.model_dump()])

    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    prediction = int(probability >= THRESHOLD)

    return {
        "prediction": prediction,
        "result": (
            "Purchase" if prediction == 1
            else "No Purchase"
        ),
        "purchase_probability": round(
            probability * 100, 2
        ),
        "confidence": round(
            max(probability, 1 - probability) * 100, 2
        )
    }