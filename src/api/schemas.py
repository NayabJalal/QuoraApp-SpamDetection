from pydantic import BaseModel, Field, field_validator
from typing import List
class PredictionRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=5000
    )
    @field_validator("message")
    @classmethod
    def validate_message(cls, value):
        if not value.strip():
            raise ValueError("Message cannot contain only whitespace.")

        return value

class PredictionResponse(BaseModel):
    prediction: str
    decision_score: float

class BatchPredictionRequest(BaseModel):
    messages: List[str] = Field(
        min_length=1,
        max_length=100
    )

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, values):
        if not all(message.strip() for message in values):
            raise ValueError("Messages cannot be empty.")

        return values


class BatchPredictionResponse(BaseModel):
    results: List[PredictionResponse]