"""
Model definitions for fraud detection.
Includes Bagging and Boosting ensemble methods.
"""

from sklearn.ensemble import (
    RandomForestClassifier, BaggingClassifier, ExtraTreesClassifier,
    AdaBoostClassifier, GradientBoostingClassifier
)
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class ModelFactory:
    """Factory for creating ensemble models."""
    
    @staticmethod
    def random_forest(n_estimators=100, max_depth=15, random_state=42, 
                      class_weight='balanced', n_jobs=-1):
        """Random Forest - Bagging with feature randomness."""
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=n_jobs,
            min_samples_split=10,
            min_samples_leaf=5
        )
    
    @staticmethod
    def bagged_decision_trees(n_estimators=100, random_state=42, 
                             max_depth=15, n_jobs=-1):
        """Pure Bagging with Decision Trees."""
        return BaggingClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=max_depth),
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
            bootstrap=True
        )
    
    @staticmethod
    def extra_trees(n_estimators=100, max_depth=15, random_state=42,
                    class_weight='balanced', n_jobs=-1):
        """Extra Trees - Extremely randomized bagging variant."""
        return ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=n_jobs,
            min_samples_split=10,
            min_samples_leaf=5
        )
    
    @staticmethod
    def adaboost(n_estimators=100, learning_rate=1.0, random_state=42):
        """AdaBoost - Sequential reweighting of misclassified samples."""
        return AdaBoostClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=5),
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
            algorithm='SAMME'
        )
    
    @staticmethod
    def xgboost_model(n_estimators=100, max_depth=5, learning_rate=0.1,
                     subsample=0.8, colsample_bytree=0.8, 
                     scale_pos_weight=None, random_state=42):
        """XGBoost - Gradient boosting with regularization."""
        params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'random_state': random_state,
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'tree_method': 'hist',
            'objective': 'binary:logistic'
        }
        
        if scale_pos_weight:
            params['scale_pos_weight'] = scale_pos_weight
        
        return xgb.XGBClassifier(**params)
    
    @staticmethod
    def lightgbm_model(n_estimators=100, max_depth=5, learning_rate=0.1,
                      num_leaves=31, scale_pos_weight=None, random_state=42):
        """LightGBM - Leaf-wise boosting variant."""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed. Install with: pip install lightgbm")
        
        params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'num_leaves': num_leaves,
            'random_state': random_state,
            'objective': 'binary',
            'verbose': -1
        }
        
        if scale_pos_weight:
            params['is_unbalance'] = True
        
        return lgb.LGBMClassifier(**params)
    
    @staticmethod
    def gradient_boosting(n_estimators=100, max_depth=5, learning_rate=0.1,
                         subsample=0.8, random_state=42):
        """Scikit-learn Gradient Boosting."""
        return GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=random_state,
            min_samples_split=10,
            min_samples_leaf=5
        )


class ModelConfig:
    """Hyperparameter configurations for models."""
    
    BAGGING_MODELS = {
        'Random Forest': {
            'model_fn': ModelFactory.random_forest,
            'params': {
                'n_estimators': 100,
                'max_depth': 15,
                'random_state': 42
            }
        },
        'Bagged Trees': {
            'model_fn': ModelFactory.bagged_decision_trees,
            'params': {
                'n_estimators': 100,
                'max_depth': 15,
                'random_state': 42
            }
        },
        'Extra Trees': {
            'model_fn': ModelFactory.extra_trees,
            'params': {
                'n_estimators': 100,
                'max_depth': 15,
                'random_state': 42
            }
        }
    }
    
    BOOSTING_MODELS = {
        'AdaBoost': {
            'model_fn': ModelFactory.adaboost,
            'params': {
                'n_estimators': 100,
                'learning_rate': 1.0,
                'random_state': 42
            }
        },
        'XGBoost': {
            'model_fn': ModelFactory.xgboost_model,
            'params': {
                'n_estimators': 100,
                'max_depth': 5,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        },
        'Gradient Boosting': {
            'model_fn': ModelFactory.gradient_boosting,
            'params': {
                'n_estimators': 100,
                'max_depth': 5,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'random_state': 42
            }
        }
    }
