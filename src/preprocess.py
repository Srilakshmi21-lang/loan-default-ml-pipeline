"""
preprocess.py — Feature engineering and data cleaning
Loan Default Prediction Pipeline
Author: Srilakshmi Gorrepati
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os
import pickle


PROCESSED_PATH = "data/processed/"
MISSING_THRESHOLD = 0.40  # Drop columns with >40% missing


def drop_high_missing(df: pd.DataFrame, threshold: float = MISSING_THRESHOLD) -> pd.DataFrame:
    """Remove columns with too many missing values."""
    missing_pct = df.isnull().sum() / len(df)
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
    print(f"🗑️  Dropping {len(cols_to_drop)} columns with >{threshold:.0%} missing data")
    return df.drop(columns=cols_to_drop)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-driven features that go beyond raw columns.
    These ratios capture financial behavior better than raw amounts.
    """
    print("⚙️  Engineering features...")

    # --- Financial Ratio Features ---
    # How much credit is the applicant taking relative to their income?
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    
    # Monthly payment burden as a fraction of income
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    
    # Implied loan term in months — longer term = more risk exposure
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1)
    
    # Goods price as fraction of credit — underfunded purchases may signal stress
    df["GOODS_CREDIT_RATIO"] = df["AMT_GOODS_PRICE"] / (df["AMT_CREDIT"] + 1)

    # --- Employment Features ---
    # 365243 is a sentinel value meaning "unemployed/retired" — flag it separately
    df["DAYS_EMPLOYED_ANOMALY"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    
    # Employment ratio — what fraction of life has applicant been employed?
    df["DAYS_EMPLOYED_RATIO"] = df["DAYS_EMPLOYED"] / (df["DAYS_BIRTH"].abs() + 1)

    # --- Age Features ---
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365).round(1)
    
    # Young applicants (<30) have historically higher default rates
    df["IS_YOUNG_APPLICANT"] = (df["AGE_YEARS"] < 30).astype(int)

    # --- Document Submission Features ---
    # Number of missing documents — incomplete applications correlate with default
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT")]
    if doc_cols:
        df["DOCS_SUBMITTED"] = df[doc_cols].sum(axis=1)

    print(f"   ✅ Created 8 engineered features")
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill remaining missing values — median for numeric, mode for categorical."""
    print("🔧 Handling missing values...")
    
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    
    print(f"   ✅ Imputed {len(numeric_cols)} numeric + {len(cat_cols)} categorical columns")
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Label encode categorical columns. Returns df and encoder map."""
    print("🔤 Encoding categorical features...")
    
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    encoders = {}
    
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    
    print(f"   ✅ Encoded {len(cat_cols)} categorical columns")
    return df, encoders


def preprocess(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Full preprocessing pipeline: drop → engineer → impute → encode."""
    
    print("\n🚀 Starting preprocessing pipeline...")
    print(f"   Input shape: {df.shape}")
    
    df = drop_high_missing(df)
    df = engineer_features(df)
    df = handle_missing(df)
    df, encoders = encode_categoricals(df)
    
    # Drop ID column — not a feature
    if "SK_ID_CURR" in df.columns:
        df = df.drop(columns=["SK_ID_CURR"])
    
    print(f"\n✅ Preprocessing complete. Output shape: {df.shape}")
    
    if save:
        os.makedirs(PROCESSED_PATH, exist_ok=True)
        df.to_csv(f"{PROCESSED_PATH}processed_data.csv", index=False)
        
        with open(f"{PROCESSED_PATH}encoders.pkl", "wb") as f:
            pickle.dump(encoders, f)
        
        print(f"📁 Saved to {PROCESSED_PATH}processed_data.csv")
    
    return df


if __name__ == "__main__":
    from ingest import load_data
    df = load_data()
    df_clean = preprocess(df)
    print(df_clean.head())
