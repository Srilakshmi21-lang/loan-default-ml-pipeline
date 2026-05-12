"""
predict.py — Prediction logic (used by API and standalone)
Loan Default Prediction Pipeline
Author: Srilakshmi Gorrepati
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path


MODEL_PATH = "models/model.pkl"


def load_model(path: str = MODEL_PATH) -> dict:
    """Load the serialized model artifact."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found at {path}. Run train.py first.")
    
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    
    return artifact


def predict_single(features: dict, artifact: dict = None) -> dict:
    """
    Predict default probability for a single applicant.
    
    Args:
        features: dict of feature name → value
        artifact: preloaded model artifact (optional, loads from disk if None)
    
    Returns:
        dict with probability, risk label, and model version
    """
    if artifact is None:
        artifact = load_model()
    
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    
    # Build input array in correct column order
    input_row = [features.get(col, 0) for col in feature_names]
    X = np.array([input_row])
    
    probability = float(model.predict_proba(X)[0][1])
    
    # Risk tiering — matches bank risk frameworks
    if probability < 0.3:
        risk_label = "LOW RISK"
        recommendation = "Approve"
    elif probability < 0.6:
        risk_label = "MEDIUM RISK"
        recommendation = "Review Manually"
    else:
        risk_label = "HIGH RISK"
        recommendation = "Decline"
    
    return {
        "default_probability": round(probability, 4),
        "risk_label": risk_label,
        "recommendation": recommendation,
        "model_version": artifact.get("version", "v1"),
        "model_type": artifact.get("model_name", "XGBoost")
    }


def predict_batch(df: pd.DataFrame, artifact: dict = None) -> pd.DataFrame:
    """
    Predict default probability for a batch of applicants.
    
    Args:
        df: DataFrame with feature columns
        artifact: preloaded model artifact (optional)
    
    Returns:
        Original DataFrame with appended prediction columns
    """
    if artifact is None:
        artifact = load_model()
    
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    
    # Align columns
    X = df.reindex(columns=feature_names, fill_value=0)
    
    probabilities = model.predict_proba(X)[:, 1]
    
    df = df.copy()
    df["default_probability"] = probabilities.round(4)
    df["risk_label"] = pd.cut(
        probabilities,
        bins=[0, 0.3, 0.6, 1.0],
        labels=["LOW RISK", "MEDIUM RISK", "HIGH RISK"]
    )
    
    return df


if __name__ == "__main__":
    # Quick test with dummy data
    sample = {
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
    
    result = predict_single(sample)
    print("\n🔮 Prediction Result:")
    for k, v in result.items():
        print(f"   {k}: {v}")
