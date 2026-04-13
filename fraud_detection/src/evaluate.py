"""
Unified evaluation metrics for fraud detection models.
Focuses on imbalanced classification metrics.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, auc,
    f1_score, precision_score, recall_score, confusion_matrix,
    classification_report, roc_curve, average_precision_score,
    brier_score_loss, calibration_curve
)
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')


class FraudEvaluator:
    """Comprehensive evaluation for fraud detection models."""
    
    def __init__(self, y_true, y_pred, y_pred_proba=None):
        """
        Initialize evaluator.
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        y_pred_proba : array-like, optional
            Predicted probabilities
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_pred_proba = y_pred_proba
        self.metrics = {}
    
    def compute_all_metrics(self):
        """Compute all evaluation metrics."""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = (self.y_pred == self.y_true).mean()
        metrics['precision'] = precision_score(self.y_true, self.y_pred, zero_division=0)
        metrics['recall'] = recall_score(self.y_true, self.y_pred, zero_division=0)
        metrics['f1'] = f1_score(self.y_true, self.y_pred, zero_division=0)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(self.y_true, self.y_pred).ravel()
        metrics['tn'] = tn
        metrics['fp'] = fp
        metrics['fn'] = fn
        metrics['tp'] = tp
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Probability-based metrics
        if self.y_pred_proba is not None:
            if len(self.y_pred_proba.shape) > 1:
                y_proba = self.y_pred_proba[:, 1]
            else:
                y_proba = self.y_pred_proba
            
            metrics['roc_auc'] = roc_auc_score(self.y_true, y_proba)
            metrics['pr_auc'] = average_precision_score(self.y_true, y_proba)
            metrics['brier_score'] = brier_score_loss(self.y_true, y_proba)
        else:
            metrics['roc_auc'] = None
            metrics['pr_auc'] = None
            metrics['brier_score'] = None
        
        self.metrics = metrics
        return metrics
    
    def get_roc_curve(self):
        """Get ROC curve coordinates."""
        if self.y_pred_proba is None:
            return None, None, None
        
        y_proba = self.y_pred_proba[:, 1] if len(self.y_pred_proba.shape) > 1 else self.y_pred_proba
        fpr, tpr, thresholds = roc_curve(self.y_true, y_proba)
        return fpr, tpr, roc_auc_score(self.y_true, y_proba)
    
    def get_pr_curve(self):
        """Get Precision-Recall curve coordinates."""
        if self.y_pred_proba is None:
            return None, None, None
        
        y_proba = self.y_pred_proba[:, 1] if len(self.y_pred_proba.shape) > 1 else self.y_pred_proba
        precision, recall, thresholds = precision_recall_curve(self.y_true, y_proba)
        pr_auc = auc(recall, precision)
        return precision, recall, pr_auc
    
    def get_calibration_curve(self, n_bins=10):
        """Get calibration curve."""
        if self.y_pred_proba is None:
            return None, None
        
        y_proba = self.y_pred_proba[:, 1] if len(self.y_pred_proba.shape) > 1 else self.y_pred_proba
        prob_true, prob_pred = calibration_curve(self.y_true, y_proba, n_bins=n_bins)
        return prob_true, prob_pred
    
    def threshold_metrics(self, thresholds=None):
        """Compute metrics at various decision thresholds."""
        if self.y_pred_proba is None:
            raise ValueError("Probabilities required for threshold analysis")
        
        y_proba = self.y_pred_proba[:, 1] if len(self.y_pred_proba.shape) > 1 else self.y_pred_proba
        
        if thresholds is None:
            thresholds = np.arange(0.1, 1.0, 0.1)
        
        results = []
        for threshold in thresholds:
            y_pred_thresh = (y_proba >= threshold).astype(int)
            precision = precision_score(self.y_true, y_pred_thresh, zero_division=0)
            recall = recall_score(self.y_true, y_pred_thresh, zero_division=0)
            f1 = f1_score(self.y_true, y_pred_thresh, zero_division=0)
            
            results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1
            })
        
        return pd.DataFrame(results)
    
    def summary_report(self):
        """Generate summary report."""
        self.compute_all_metrics()
        
        report = f"""
        ============ Classification Metrics ============
        Accuracy:       {self.metrics['accuracy']:.4f}
        Precision:      {self.metrics['precision']:.4f}
        Recall:         {self.metrics['recall']:.4f}
        F1-Score:       {self.metrics['f1']:.4f}
        Specificity:    {self.metrics['specificity']:.4f}
        
        ============ Probability Metrics ============
        ROC-AUC:        {self.metrics['roc_auc']:.4f if self.metrics['roc_auc'] else 'N/A'}
        PR-AUC:         {self.metrics['pr_auc']:.4f if self.metrics['pr_auc'] else 'N/A'}
        Brier Score:    {self.metrics['brier_score']:.4f if self.metrics['brier_score'] else 'N/A'}
        
        ============ Confusion Matrix ============
        TP: {self.metrics['tp']}, FP: {self.metrics['fp']}
        FN: {self.metrics['fn']}, TN: {self.metrics['tn']}
        """
        return report


class ModelComparison:
    """Compare multiple models."""
    
    def __init__(self):
        self.results = []
    
    def add_model(self, model_name, y_true, y_pred, y_pred_proba=None):
        """Add model results."""
        evaluator = FraudEvaluator(y_true, y_pred, y_pred_proba)
        metrics = evaluator.compute_all_metrics()
        metrics['model'] = model_name
        self.results.append(metrics)
    
    def comparison_dataframe(self):
        """Get comparison as DataFrame."""
        df = pd.DataFrame(self.results)
        # Reorder columns
        cols = ['model'] + [c for c in df.columns if c != 'model']
        return df[cols].set_index('model')
    
    def get_ranks(self):
        """Rank models by key metrics."""
        df = self.comparison_dataframe()
        
        rankings = {}
        for metric in ['roc_auc', 'pr_auc', 'f1', 'precision', 'recall']:
            if metric in df.columns:
                rankings[metric] = df[metric].rank(ascending=False).astype(int)
        
        return pd.DataFrame(rankings)
