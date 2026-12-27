from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from fastapi import Request
from fastapi.responses import JSONResponse
from src.api.predictor import (
    predict_spam,
    predict_multiple,
    is_Model_Ready,
    load_model_artifacts
)
from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
    )

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_artifacts()

    yield

app = FastAPI(lifespan=lifespan)

@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected server error occurred."
        }
    )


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
    return predict_spam(request.message)

@app.post(
    "/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    results = predict_multiple(request.messages)
    return {"results": results}
