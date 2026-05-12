# 🏦 Loan Default Prediction — End-to-End ML Pipeline

![Python](https://img.shields.io/badge/Python-3.10-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103-green)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

## 📌 Problem Statement

Financial institutions lose billions annually to loan defaults. This project builds a **production-grade machine learning pipeline** that predicts the probability of a borrower defaulting on a loan — moving from raw data ingestion all the way to a live REST API.

Built on the real-world **Home Credit Default Risk** dataset (300,000+ applicants, 122 features).

---

## 🏗️ Architecture

```
Raw Data (Kaggle)
      │
      ▼
 Data Ingestion (ingest.py)
      │
      ▼
 EDA & Profiling (01_eda.ipynb)
      │
      ▼
 Feature Engineering (preprocess.py)
      │
      ▼
 Model Training — 3 Models Compared (train.py)
      │
      ▼
 Best Model Serialized → model.pkl
      │
      ▼
 FastAPI REST API (api/main.py)
      │
      ▼
 Dockerized & Deployed (AWS EC2)
```

---

## 📊 Results

| Model                | ROC-AUC | Notes                        |
|----------------------|---------|------------------------------|
| Logistic Regression  | 0.6134   | Baseline                     |
| Random Forest        | 0.6420   | Ensemble, handles nonlinearity |
| **XGBoost**          | **0.7213** | **Best — deployed to API** |

> Class imbalance handled via **SMOTE** (Synthetic Minority Oversampling Technique)

---

## 🔧 Key Features Engineered

| Feature | Business Logic |
|---|---|
| `CREDIT_INCOME_RATIO` | How much credit relative to income |
| `ANNUITY_INCOME_RATIO` | Monthly payment burden vs income |
| `CREDIT_TERM` | Implied loan duration |
| `DAYS_EMPLOYED_RATIO` | Employment stability relative to age |
| `DAYS_EMPLOYED_ANOMALY` | Flag for known bad data values |
| `AGE_YEARS` | Human-readable age from days |

---

## 🚀 Tech Stack

| Layer | Technology |
|---|---|
| Data Processing | Python, Pandas, NumPy |
| EDA | Matplotlib, Seaborn, Missingno |
| Modeling | Scikit-learn, XGBoost, Imbalanced-learn |
| API | FastAPI, Uvicorn, Pydantic |
| Containerization | Docker |
| Deployment | AWS EC2 (Free Tier) |

---

## 📁 Project Structure

```
loan-default-ml-pipeline/
│
├── data/
│   ├── raw/                  # Original Kaggle data (not committed — see below)
│   └── processed/            # Cleaned, engineered features
│
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│   ├── ingest.py             # Data loading utilities
│   ├── preprocess.py         # Cleaning & feature engineering
│   ├── train.py              # Model training, evaluation, serialization
│   └── predict.py            # Prediction logic
│
├── api/
│   └── main.py               # FastAPI application
│
├── models/
│   └── model.pkl             # Serialized best model (XGBoost)
│
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## ⚙️ How to Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/Srilakshmi21-lang/loan-default-ml-pipeline.git
cd loan-default-ml-pipeline
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Go to: https://www.kaggle.com/c/home-credit-default-risk/data
- Download `application_train.csv` → place in `data/raw/`

### 4. Run the pipeline
```bash
python src/ingest.py       # Load & validate data
python src/preprocess.py   # Clean & engineer features
python src/train.py        # Train models & save best
```

### 5. Start the API
```bash
uvicorn api.main:app --reload
```
Visit: `http://localhost:8000/docs` for interactive Swagger UI

---

## 🐳 Run with Docker

```bash
docker build -t loan-default-api .
docker run -p 8000:8000 loan-default-api
```

---

## 🔌 API Usage

### Predict endpoint
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "AMT_INCOME_TOTAL": 135000,
    "AMT_CREDIT": 406597,
    "AMT_ANNUITY": 24903,
    "DAYS_BIRTH": -14000,
    "DAYS_EMPLOYED": -2500,
    "CREDIT_INCOME_RATIO": 3.01,
    "ANNUITY_INCOME_RATIO": 0.18,
    "AGE_YEARS": 38.3
  }'
```

### Response
```json
{
  "default_probability": 0.1832,
  "risk_label": "LOW RISK",
  "model_version": "xgboost-v1"
}
```

---

## 📓 Notebook Highlights

- **01_eda.ipynb** — Class imbalance analysis, missing value heatmaps, correlation with target, distribution plots by default status
- **02_feature_engineering.ipynb** — Domain-driven ratio features, anomaly flags, encoding strategy
- **03_model_training.ipynb** — 3-model comparison, ROC curves, feature importance, SHAP values

---

## 💡 Business Insights

1. **Credit-to-Income ratio > 3.5** is the strongest predictor of default risk
2. **Employment anomaly flag** (365243 days employed) reveals ~8% of applicants with suspicious data — all high risk
3. **Applicants under 28** show 2.3x higher default rates regardless of income level
4. Overtime + low income satisfaction causes cascading default risk (consistent with BOKF findings)

---

## 🗂️ Data Note

Raw data not committed to GitHub per Kaggle's terms of use.  
Download from: https://www.kaggle.com/c/home-credit-default-risk

---

## 👩‍💻 Author

**Srilakshmi Gorrepati** — Business & Data Analyst  
📍 Jersey City, NJ | 🔗 [Portfolio](https://srilakshmigorrepati-github-io.vercel.app) | ✉️ srigorepati@gmail.com
