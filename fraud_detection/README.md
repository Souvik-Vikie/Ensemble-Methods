# Credit Card Fraud Detection: Ensemble Methods Comparison

A comprehensive project comparing **Bagging** and **Boosting** ensemble learning methods on the Kaggle Credit Card Fraud Detection dataset.

## Project Overview

This project investigates when and why to choose **Boosting over Bagging** through empirical analysis on a real-world imbalanced classification problem.

### Key Research Questions
- Does boosting outperform bagging on imbalanced data?
- How do class imbalance handling techniques (SMOTE, class weights) affect each ensemble?
- Which method produces better-calibrated probabilities?
- What are the computational trade-offs?

## Dataset

**Kaggle Credit Card Fraud Detection**
- 284,807 transactions
- 30 principal components (PCA-transformed features)
- 0.17% fraud rate (highly imbalanced)
- Download: https://www.kaggle.com/mlg-ulb/creditcardfraud

## Project Structure

```
fraud_detection/
├── data/                        # Raw + preprocessed data
│   ├── raw/                    # Downloaded CSV
│   └── processed/              # Train/test splits
├── notebooks/
│   ├── 01_EDA.ipynb           # Exploratory Data Analysis
│   ├── 02_bagging_models.ipynb # Random Forest, Extra Trees, Bagged Trees
│   ├── 03_boosting_models.ipynb# AdaBoost, XGBoost, LightGBM
│   └── 04_comparison.ipynb     # Unified comparison & research insights
├── src/
│   ├── __init__.py            # Package initialization
│   ├── preprocessing.py        # Data loading, scaling, SMOTE, train/test split
│   ├── models.py              # Model definitions & factory pattern
│   ├── evaluate.py            # Unified evaluation metrics (ROC, PR, calibration)
│   └── visualize.py           # ROC curves, PR curves, feature importance, calibration
├── report/                      # Final analysis reports & figures
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## Ensemble Methods Included

### Bagging (Parallel, Low Bias)
1. **Random Forest** - Feature randomness + row sampling
2. **Bagged Decision Trees** - Pure bagging baseline
3. **Extra Trees** - Extremely randomized splits

### Boosting (Sequential, Low Variance)
1. **AdaBoost** - Adaptive boosting with reweighting
2. **XGBoost** - Gradient boosting with L1/L2 regularization
3. **LightGBM** - Leaf-wise boosting (optional)

## Class Imbalance Handling

- ✅ **SMOTE**: Synthetic minority oversampling
- ✅ **Class Weights**: Penalize false negatives more than false positives
- ✅ **Threshold Tuning**: Adjust decision boundary for Precision-Recall tradeoff

## Evaluation Framework

### Metrics for Imbalanced Data
- **ROC-AUC**: Threshold-invariant; robust to class imbalance
- **PR-AUC**: Precision-Recall area (more informative than ROC for fraud)
- **F1-Score**: Harmonic mean of precision & recall
- **Brier Score**: Probability calibration quality
- **Calibration Curves**: Reliability of predicted probabilities

## Installation & Setup

### 1. Clone/Download the project
```bash
cd fraud_detection
```

### 2. Create virtual environment (recommended)
```bash
# Using venv
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset
- Go to https://www.kaggle.com/mlg-ulb/creditcardfraud
- Download `creditcard.csv`
- Place in `fraud_detection/data/raw/creditcard.csv`

## Quick Start

### Run All Notebooks
```bash
jupyter notebook notebooks/01_EDA.ipynb
jupyter notebook notebooks/02_bagging_models.ipynb
jupyter notebook notebooks/03_boosting_models.ipynb
jupyter notebook notebooks/04_comparison.ipynb
```

### Or explore programmatically
```python
from src.preprocessing import FraudPreprocessor
from src.models import ModelFactory, ModelConfig
from src.evaluate import ModelComparison
from src.visualize import FraudVisualizer
import pandas as pd

# Preprocess data
preprocessor = FraudPreprocessor()
data = preprocessor.preprocess(
    'data/raw/creditcard.csv',
    apply_smote=True,
    smote_ratio=0.5
)

X_train, X_test = data['X_train'], data['X_test']
y_train, y_test = data['y_train'], data['y_test']

# Train models
rf = ModelFactory.random_forest()
rf.fit(X_train, y_train)

xgb = ModelFactory.xgboost_model()
xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# Evaluate
y_pred_rf = rf.predict(X_test)
y_pred_proba_rf = rf.predict_proba(X_test)

comparison = ModelComparison()
comparison.add_model('Random Forest', y_test, y_pred_rf, y_pred_proba_rf)
print(comparison.comparison_dataframe())

# Visualize
viz = FraudVisualizer()
fig, ax = viz.plot_roc_curves({'Random Forest': (y_test, y_pred_proba_rf)})
```

## Expected Findings

Based on literature on ensemble methods and imbalanced learning:

1. **Boosting typically outperforms bagging** on small to medium-sized imbalanced datasets due to focus on hard examples
2. **SMOTE affects boosting more negatively** than bagging (noisy synthetic samples)
3. **Class weights + boosting** = sweet spot for fraud detection
4. **XGBoost calibration > Random Forest** for probability-based decisions
5. **Bagging parallelizes better** for real-time inference

## Extension Ideas

### Advanced Techniques
- **Stacking**: Use bagging outputs as meta-features for boosting meta-learner
- **SHAP Analysis**: Model-agnostic feature attribution across ensembles
- **Hyperparameter Sensitivity**: Bias-variance impact analysis (n_estimators, depth, etc.)
- **Cost-Sensitive Learning**: Assign costs to FP vs FN (fraud costs more than false alarms)

### Real-World Deployment
- Inference latency comparison (batch scoring with bagging vs sequential boosting)
- Model compression techniques for mobile/edge fraud detection
- Online learning with streaming data

## References

1. Breiman, L. (1996). **Bagging predictors**. Machine learning, 24(2), 123-140.
2. Schapire, R. E. (2013). **Explaining AdaBoost**. In Empirical inference (pp. 37-52). Springer.
3. Chen, T., & Guestrin, C. (2016). **XGBoost: A Scalable Tree Boosting System**. KDD.
4. Dal Pozzolo, A., et al. (2015). **Calibrating Probability with Undersampling**. arXiv preprint arXiv:1505.05496.

## Author Notes

This project demonstrates:
- ✅ Professional ML pipeline design
- ✅ Rigorous comparative analysis
- ✅ Handling production challenges (class imbalance, calibration, latency)
- ✅ Research-oriented framing (not just "fit and report")

---

**Happy learning! Questions?** Open an issue or reach out.
