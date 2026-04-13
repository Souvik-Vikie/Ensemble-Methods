"""
Visualization utilities for fraud detection analysis.
Includes ROC curves, PR curves, calibration plots, and feature importance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc
import warnings

warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class FraudVisualizer:
    """Visualization utilities for fraud detection."""
    
    @staticmethod
    def plot_roc_curves(models_results, title="ROC Curves Comparison"):
        """
        Plot ROC curves for multiple models.
        
        Parameters:
        -----------
        models_results : dict
            Dictionary with model names as keys and (y_true, y_pred_proba) tuples as values
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for model_name, (y_true, y_proba) in models_results.items():
            if len(y_proba.shape) > 1:
                y_prob = y_proba[:, 1]
            else:
                y_prob = y_proba
            
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', linewidth=2)
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(alpha=0.3)
        
        return fig, ax
    
    @staticmethod
    def plot_pr_curves(models_results, title="Precision-Recall Curves"):
        """Plot Precision-Recall curves for multiple models."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for model_name, (y_true, y_proba) in models_results.items():
            if len(y_proba.shape) > 1:
                y_prob = y_proba[:, 1]
            else:
                y_prob = y_proba
            
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = auc(recall, precision)
            ax.plot(recall, precision, label=f'{model_name} (AUC = {pr_auc:.3f})', linewidth=2)
        
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(alpha=0.3)
        
        return fig, ax
    
    @staticmethod
    def plot_feature_importance(model, feature_names, top_n=15, title="Feature Importance"):
        """
        Plot feature importance from tree-based models.
        
        Parameters:
        -----------
        model : sklearn model
            Fitted model with feature_importances_ attribute
        feature_names : list
            Feature names
        top_n : int
            Number of top features to display
        """
        importances = model.feature_importances_
        indices = np.argsort(importances)[-top_n:]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(range(len(indices)), importances[indices], color='steelblue')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        return fig, ax
    
    @staticmethod
    def plot_calibration_curves(models_results, title="Calibration Curves"):
        """Plot calibration curves for multiple models."""
        from sklearn.calibration import calibration_curve
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for model_name, (y_true, y_proba) in models_results.items():
            if len(y_proba.shape) > 1:
                y_prob = y_proba[:, 1]
            else:
                y_prob = y_proba
            
            prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
            ax.plot(prob_pred, prob_true, 's-', label=model_name, linewidth=2)
        
        ax.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
        ax.set_xlabel('Mean Predicted Probability', fontsize=12)
        ax.set_ylabel('Fraction of Positives', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(alpha=0.3)
        
        return fig, ax
    
    @staticmethod
    def plot_metrics_comparison(comparison_df, metrics=['roc_auc', 'pr_auc', 'f1'], 
                               title="Model Comparison"):
        """
        Plot comparison of multiple metrics across models.
        
        Parameters:
        -----------
        comparison_df : pd.DataFrame
            DataFrame with models as index and metrics as columns
        metrics : list
            Metrics to plot
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 6))
        
        if n_metrics == 1:
            axes = [axes]
        
        for idx, metric in enumerate(metrics):
            if metric in comparison_df.columns:
                data = comparison_df[metric].sort_values(ascending=True)
                axes[idx].barh(range(len(data)), data.values, color='steelblue')
                axes[idx].set_yticks(range(len(data)))
                axes[idx].set_yticklabels(data.index)
                axes[idx].set_xlabel(metric.upper(), fontsize=12)
                axes[idx].set_title(metric.upper(), fontsize=12, fontweight='bold')
                axes[idx].grid(alpha=0.3, axis='x')
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig, axes
    
    @staticmethod
    def plot_confusion_matrices(models_results, y_true, title="Confusion Matrices"):
        """Plot confusion matrices for multiple models."""
        from sklearn.metrics import confusion_matrix
        
        n_models = len(models_results)
        fig, axes = plt.subplots(2, (n_models + 1) // 2, figsize=(6 * ((n_models + 1) // 2), 10))
        axes = axes.flatten()
        
        for idx, (model_name, y_pred) in enumerate(models_results.items()):
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
            axes[idx].set_title(model_name, fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        for idx in range(len(models_results), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig, axes
    
    @staticmethod
    def plot_threshold_analysis(threshold_df, title="Threshold Analysis"):
        """
        Plot metrics at different decision thresholds.
        
        Parameters:
        -----------
        threshold_df : pd.DataFrame
            DataFrame with columns: threshold, precision, recall, f1
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(threshold_df['threshold'], threshold_df['precision'], 
               'o-', label='Precision', linewidth=2)
        ax.plot(threshold_df['threshold'], threshold_df['recall'], 
               's-', label='Recall', linewidth=2)
        ax.plot(threshold_df['threshold'], threshold_df['f1'], 
               '^-', label='F1-Score', linewidth=2)
        
        ax.set_xlabel('Decision Threshold', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_ylim([0, 1])
        
        return fig, ax
