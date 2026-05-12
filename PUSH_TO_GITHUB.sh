# 🚀 HOW TO PUSH THIS PROJECT TO YOUR GITHUB
# Run these commands in your terminal, one by one.

# -----------------------------------------------
# STEP 1: Create a new repo on GitHub
# -----------------------------------------------
# Go to: https://github.com/new
# Name it: loan-default-ml-pipeline
# Description: End-to-End ML Pipeline — Loan Default Prediction with FastAPI deployment
# Set to: Public
# Do NOT check "Add README" (we already have one)
# Click: Create repository

# -----------------------------------------------
# STEP 2: Open your terminal and navigate to where
# you unzipped this project folder
# -----------------------------------------------

cd loan-default-ml-pipeline

# -----------------------------------------------
# STEP 3: Initialize git and push
# -----------------------------------------------

git init
git add .
git commit -m "feat: initial project — end-to-end ML pipeline with FastAPI"
git branch -M main
git remote add origin https://github.com/Srilakshmi21-lang/loan-default-ml-pipeline.git
git push -u origin main

# -----------------------------------------------
# STEP 4: Pin this repo on your GitHub profile
# -----------------------------------------------
# Go to: https://github.com/Srilakshmi21-lang
# Click "Customize your pins"
# Add: loan-default-ml-pipeline
# This makes it visible on your profile page!

# -----------------------------------------------
# STEP 5: After you run the pipeline locally,
# push your results (plots, notebook outputs)
# -----------------------------------------------

git add models/roc_curves.png models/feature_importance.png
git add notebooks/
git commit -m "results: add ROC curves, feature importance, notebook outputs"
git push
