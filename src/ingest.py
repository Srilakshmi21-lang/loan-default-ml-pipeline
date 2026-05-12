"""
ingest.py — Data loading and validation
Loan Default Prediction Pipeline
Author: Srilakshmi Gorrepati
"""

import pandas as pd
import numpy as np
import os
import sys


DATA_RAW_PATH = "data/raw/application_train.csv"
DATA_PROCESSED_PATH = "data/processed/"


def load_data(filepath: str = DATA_RAW_PATH) -> pd.DataFrame:
    """Load raw data and run basic validation checks."""
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        print("📥 Download from: https://www.kaggle.com/c/home-credit-default-risk/data")
        print("   Place application_train.csv in data/raw/")
        sys.exit(1)

    print(f"📂 Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    
    print(f"✅ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    _validate(df)
    
    return df


def _validate(df: pd.DataFrame) -> None:
    """Run data quality checks and print a report."""
    
    print("\n📊 Data Quality Report")
    print("=" * 40)
    
    # Target distribution
    target_counts = df["TARGET"].value_counts(normalize=True)
    print(f"\nTarget Distribution:")
    print(f"  Non-Default (0): {target_counts[0]:.1%}")
    print(f"  Default    (1): {target_counts[1]:.1%}")
    print(f"  ⚠️  Class imbalance detected — SMOTE will be applied during training")
    
    # Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    high_missing = missing_pct[missing_pct > 40]
    
    print(f"\nMissing Values:")
    print(f"  Columns with >40% missing: {len(high_missing)}")
    print(f"  These will be dropped during preprocessing")
    
    # Data types
    print(f"\nColumn Types:")
    print(f"  Numeric  : {df.select_dtypes(include=np.number).shape[1]}")
    print(f"  Categorical: {df.select_dtypes(include='object').shape[1]}")
    
    print("\n✅ Validation complete\n")


def get_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary DataFrame of features with missing % and dtype."""
    summary = pd.DataFrame({
        "dtype": df.dtypes,
        "missing_count": df.isnull().sum(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2),
        "unique_values": df.nunique()
    })
    return summary.sort_values("missing_pct", ascending=False)


if __name__ == "__main__":
    df = load_data()
    summary = get_feature_summary(df)
    
    os.makedirs(DATA_PROCESSED_PATH, exist_ok=True)
    summary.to_csv(f"{DATA_PROCESSED_PATH}feature_summary.csv")
    print(f"📁 Feature summary saved to {DATA_PROCESSED_PATH}feature_summary.csv")
