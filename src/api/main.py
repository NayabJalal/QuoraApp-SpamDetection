from fastapi import FastAPI, HTTPException
from src.api.predictor import (
    predict_spam,
    predict_multiple,
    is_Model_Ready
)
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

@app.get("/live")
def  liveness_check():
    return{
        "status" : "alive"
    }

@app.get("/ready")
def readyness_check():
    if is_Model_Ready():
        return{
            "status" : "ready",
            "model_loaded" : True
        }
    raise HTTPException(
        status_code=503,
        detail={
            "status" : "Not_ready",
            "model_loaded" : False
        }
    )

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        return predict_spam(request.message)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during prediction."
        )

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse
)
def predict_batch(request: BatchPredictionRequest):
    try:
        results = predict_multiple(request.messages)

        return {"results": results}

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during batch prediction."
        )
