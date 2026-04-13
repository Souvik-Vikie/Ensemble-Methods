"""
Fraud Detection Ensemble Methods Comparison
============================================

A comprehensive project comparing Bagging and Boosting ensemble methods
on the Credit Card Fraud Detection dataset.

Modules:
--------
- preprocessing: Data loading, scaling, SMOTE, train/test split
- models: Model definitions and factory for Bagging/Boosting methods
- evaluate: Comprehensive evaluation metrics for imbalanced classification
- visualize: Visualization utilities for ROC, PR curves, calibration, feature importance
"""

from .preprocessing import FraudPreprocessor, get_class_weights
from .models import ModelFactory, ModelConfig
from .evaluate import FraudEvaluator, ModelComparison
from .visualize import FraudVisualizer

__all__ = [
    'FraudPreprocessor',
    'get_class_weights',
    'ModelFactory',
    'ModelConfig',
    'FraudEvaluator',
    'ModelComparison',
    'FraudVisualizer'
]

__version__ = '1.0.0'
