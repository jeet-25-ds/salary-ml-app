from fastapi import FastAPI
from pydantic import BaseModel
from predict import predict_salary

app = FastAPI(
    title="Salary Prediction API",
    description="Predict salary using ML models",
    version="1.0"
)

class PredictionRequest(BaseModel):
    model: str
    features: dict

@app.get("/")
def home():
    return {"message": "API Running"}

@app.post("/predict")
def predict(request: PredictionRequest):
    return predict_salary(request.dict())