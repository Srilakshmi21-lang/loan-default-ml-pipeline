"""
main.py — FastAPI REST API for Loan Default Prediction
Author: Srilakshmi Gorrepati
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import sys
import os

# Allow imports from src/
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.predict import load_model, predict_single


# --- App Setup ---

app = FastAPI(
    title="Loan Default Prediction API",
    description=(
        "Production ML API that predicts the probability of loan default "
        "using an XGBoost model trained on 300K+ real-world applicants. "
        "Built by Srilakshmi Gorrepati."
    ),
    version="1.0.0",
    contact={
        "name": "Srilakshmi Gorrepati",
        "email": "srigorepati@gmail.com",
        "url": "https://srilakshmigorrepati-github-io.vercel.app"
    }
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load model at startup (not per-request)
try:
    MODEL_ARTIFACT = load_model()
    print(f"✅ Model loaded: {MODEL_ARTIFACT.get('model_name')} | AUC: {MODEL_ARTIFACT.get('auc', 'N/A')}")
except FileNotFoundError:
    MODEL_ARTIFACT = None
    print("⚠️  Model not found — run src/train.py first")


# --- Request / Response Schemas ---

class LoanApplication(BaseModel):
    AMT_INCOME_TOTAL: float = Field(..., example=135000, description="Annual income in USD")
    AMT_CREDIT: float = Field(..., example=406597, description="Loan amount requested")
    AMT_ANNUITY: float = Field(..., example=24903, description="Monthly annuity payment")
    DAYS_BIRTH: int = Field(..., example=-14000, description="Age in days (negative)")
    DAYS_EMPLOYED: int = Field(..., example=-2500, description="Days employed (negative). Use 0 if unemployed.")
    CREDIT_INCOME_RATIO: float = Field(..., example=3.01, description="AMT_CREDIT / AMT_INCOME_TOTAL")
    ANNUITY_INCOME_RATIO: float = Field(..., example=0.18, description="AMT_ANNUITY / AMT_INCOME_TOTAL")
    AGE_YEARS: float = Field(..., example=38.3, description="Applicant age in years")
    DAYS_EMPLOYED_ANOMALY: int = Field(default=0, example=0, description="1 if DAYS_EMPLOYED was 365243 (anomaly)")
    IS_YOUNG_APPLICANT: int = Field(default=0, example=0, description="1 if applicant is under 30")

    class Config:
        json_schema_extra = {
            "example": {
                "AMT_INCOME_TOTAL": 135000,
                "AMT_CREDIT": 406597,
                "AMT_ANNUITY": 24903,
                "DAYS_BIRTH": -14000,
                "DAYS_EMPLOYED": -2500,
                "CREDIT_INCOME_RATIO": 3.01,
                "ANNUITY_INCOME_RATIO": 0.18,
                "AGE_YEARS": 38.3,
                "DAYS_EMPLOYED_ANOMALY": 0,
                "IS_YOUNG_APPLICANT": 0
            }
        }


class PredictionResponse(BaseModel):
    default_probability: float
    risk_label: str
    recommendation: str
    model_version: str
    model_type: str


# --- Endpoints ---

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Loan Default Prediction API",
        "status": "live",
        "model_loaded": MODEL_ARTIFACT is not None,
        "docs": "/docs"
    }


@app.get("/health", tags=["Health"])
def health():
    if MODEL_ARTIFACT is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "healthy",
        "model": MODEL_ARTIFACT.get("model_name"),
        "auc": MODEL_ARTIFACT.get("auc"),
        "version": MODEL_ARTIFACT.get("version")
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(application: LoanApplication):
    """
    Predict the probability of loan default for a single applicant.
    
    - **default_probability**: 0–1 score (higher = more likely to default)
    - **risk_label**: LOW / MEDIUM / HIGH RISK
    - **recommendation**: Approve / Review Manually / Decline
    """
    if MODEL_ARTIFACT is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. Please run src/train.py first."
        )
    
    features = application.model_dump()
    result = predict_single(features, artifact=MODEL_ARTIFACT)
    
    return PredictionResponse(**result)


@app.get("/model-info", tags=["Model"])
def model_info():
    """Return metadata about the deployed model."""
    if MODEL_ARTIFACT is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": MODEL_ARTIFACT.get("model_name"),
        "version": MODEL_ARTIFACT.get("version"),
        "roc_auc": MODEL_ARTIFACT.get("auc"),
        "features_count": len(MODEL_ARTIFACT.get("feature_names", [])),
        "training_data": "Home Credit Default Risk (Kaggle)",
        "class_imbalance_handling": "SMOTE",
        "author": "Srilakshmi Gorrepati"
    }
