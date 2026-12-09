# Online Shoppers Purchasing Intention

Binary classification project predicting whether an e-commerce site visit ends in a
purchase, using the [UCI Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
(12,330 sessions, ~85/15 class imbalance between non-purchase and purchase).

## What it does

- Exploratory analysis of purchase rate by month, visitor type, day type (weekend vs
  weekday), plus a multicollinearity heatmap and univariate outlier checks
- Three model families — Logistic Regression, Decision Tree, Random Forest — each
  tuned via grid search and cross-validation, with and without SMOTE oversampling
  for the minority (purchase) class
- Feature selection via RFECV (recursive feature elimination with cross-validation)
  for the logistic regression branch
- Leak-safe preprocessing throughout: scaler fit on training data only, SMOTE applied
  only to training folds, stratified train/test splitting to preserve class balance

## Results

Best cross-validated ROC-AUC by model (grid search, 5-fold CV):

| Model | SMOTE | Best CV ROC-AUC |
|---|---|---|
| Logistic Regression | Yes (0.5 ratio) | 0.910 |
| Decision Tree | Yes (0.3 ratio) | 0.927 |
| Random Forest | Yes (0.3 ratio) | 0.932 |

SMOTE's sampling ratio and hyperparameters were themselves grid-searched per model
rather than fixed, since the right amount of oversampling differs by model family.

## Tech stack

Python · Pandas · scikit-learn · imbalanced-learn (SMOTE) · Seaborn/Matplotlib

## Running it yourself

```bash
pip install -r requirements.txt
```

Download the dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
and place `online_shoppers_intention.csv` in a `data/` folder, then run the notebook.

## Notes

Originally built and run in Google Colab; this repo version uses a relative `data/`
path so it runs anywhere.
