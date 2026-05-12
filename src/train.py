"""
train.py — Model training, evaluation, and serialization
Loan Default Prediction Pipeline
Author: Srilakshmi Gorrepati
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns


PROCESSED_PATH = "data/processed/processed_data.csv"
MODELS_PATH = "models/"
TARGET_COL = "TARGET"


def load_processed_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the preprocessed dataset."""
    if not os.path.exists(PROCESSED_PATH):
        print("❌ Processed data not found. Run preprocess.py first.")
        raise FileNotFoundError(PROCESSED_PATH)
    
    df = pd.read_csv(PROCESSED_PATH)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    
    print(f"✅ Loaded processed data: {X.shape[0]:,} rows × {X.shape[1]} features")
    return X, y


def apply_smote(X_train, y_train):
    """Handle class imbalance using SMOTE."""
    print("\n⚖️  Applying SMOTE to balance classes...")
    print(f"   Before: {dict(y_train.value_counts())}")
    
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    
    print(f"   After:  {dict(pd.Series(y_res).value_counts())}")
    return X_res, y_res


def get_models() -> dict:
    """Define the three candidate models."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=0.01,
            solver="lbfgs",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=50,
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }


def train_and_evaluate(X_train, X_test, y_train, y_test) -> dict:
    """Train all models and return evaluation results."""
    
    X_train_res, y_train_res = apply_smote(X_train, y_train)
    models = get_models()
    results = {}
    
    print("\n🏋️  Training models...\n")
    print(f"{'Model':<25} {'ROC-AUC':>10} {'Status'}")
    print("-" * 50)
    
    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            "model": model,
            "auc": auc,
            "y_prob": y_prob,
            "y_pred": y_pred
        }
        
        print(f"{name:<25} {auc:>10.4f} {'✅ Best' if auc == max(r['auc'] for r in results.values()) else ''}")
    
    return results


def plot_roc_curves(results: dict, y_test, save_path: str = "models/roc_curves.png"):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(8, 6))
    
    colors = ["#2196F3", "#4CAF50", "#FF5722"]
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {res['auc']:.4f})", color=color, lw=2)
    
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Loan Default Prediction")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"📊 ROC curves saved to {save_path}")


def plot_feature_importance(model, feature_names: list, top_n: int = 20,
                             save_path: str = "models/feature_importance.png"):
    """Plot top N feature importances for tree-based models."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]
    
    plt.figure(figsize=(8, 8))
    plt.barh(range(top_n), importances[indices], color="#2196F3")
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel("Feature Importance")
    plt.title(f"Top {top_n} Most Important Features")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"📊 Feature importance saved to {save_path}")


def save_best_model(results: dict, feature_names: list):
    """Save the best-performing model."""
    os.makedirs(MODELS_PATH, exist_ok=True)
    
    best_name = max(results, key=lambda x: results[x]["auc"])
    best_model = results[best_name]["model"]
    
    model_artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": feature_names,
        "auc": results[best_name]["auc"],
        "version": "xgboost-v1"
    }
    
    with open(f"{MODELS_PATH}model.pkl", "wb") as f:
        pickle.dump(model_artifact, f)
    
    print(f"\n💾 Best model saved: {best_name} (AUC: {results[best_name]['auc']:.4f})")
    return best_model, best_name


def train(sample_size: int = None):
    """Full training pipeline."""
    print("=" * 50)
    print("🚀 Loan Default Prediction — Training Pipeline")
    print("=" * 50)
    
    X, y = load_processed_data()
    
    # Optional: use a sample for faster iteration during dev
    if sample_size:
        X = X.sample(sample_size, random_state=42)
        y = y.loc[X.index]
        print(f"📉 Using sample of {sample_size:,} rows for training")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📂 Train: {len(X_train):,} | Test: {len(X_test):,}")
    
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Plots
    plot_roc_curves(results, y_test)
    best_model, best_name = save_best_model(results, list(X.columns))
    
    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model, list(X.columns))
    
    # Print classification report for best model
    print(f"\n📋 Classification Report — {best_name}")
    print(classification_report(y_test, results[best_name]["y_pred"]))
    
    print("\n✅ Training pipeline complete!")
    return results


if __name__ == "__main__":
    train()
