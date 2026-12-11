from fastapi import FastAPI, HTTPException
from src.api.predictor import predict_spam, predict_multiple
from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
    )


app = FastAPI()

@app.get("/")
def home():
    return {
        "message": "QuoraApp AI Content Moderation API is running!"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "QuoraApp AI Content Moderation"
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    return predict_spam(request.message)

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse
)
def predict_batch(request: BatchPredictionRequest):
    results = predict_multiple(request.messages)

    return {"results": results}