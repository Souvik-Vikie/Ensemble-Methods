"""
Data preprocessing module for fraud detection.
Handles scaling, SMOTE, and train/test split.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings

warnings.filterwarnings('ignore')


class FraudPreprocessor:
    """Unified preprocessing for fraud detection dataset."""
    
    def __init__(self, test_size=0.3, random_state=42, scaler_type='robust'):
        """
        Initialize preprocessor.
        
        Parameters:
        -----------
        test_size : float
            Proportion of data for testing
        random_state : int
            Random seed for reproducibility
        scaler_type : str
            'robust' or 'standard' scaler
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler_type = scaler_type
        self.scaler = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self, filepath):
        """Load CSV data."""
        return pd.read_csv(filepath)
    
    def handle_missing_values(self, df, strategy='drop'):
        """Handle missing values."""
        if strategy == 'drop':
            return df.dropna()
        elif strategy == 'mean':
            return df.fillna(df.mean())
        return df
    
    def scale_features(self, X_train, X_test=None):
        """Scale features using specified scaler."""
        if self.scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            self.scaler = StandardScaler()
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        return X_train_scaled
    
    def split_data(self, X, y):
        """Split data into train/test sets."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y  # Maintain class distribution
        )
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def apply_smote(self, X_train, y_train, sampling_strategy=0.5):
        """Apply SMOTE to training data."""
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        return X_resampled, y_resampled
    
    def preprocess(self, filepath, apply_smote=False, smote_ratio=0.5):
        """
        Full preprocessing pipeline.
        
        Parameters:
        -----------
        filepath : str
            Path to CSV data
        apply_smote : bool
            Whether to apply SMOTE to training data
        smote_ratio : float
            SMOTE sampling strategy ratio
            
        Returns:
        --------
        dict : Dictionary with train/test splits
        """
        # Load and clean
        df = self.load_data(filepath)
        df = self.handle_missing_values(df)
        
        # Separate features and target
        X = df.drop('Class', axis=1)  # Adjust column name if different
        y = df['Class']
        
        # Split
        self.split_data(X, y)
        
        # Scale
        self.X_train, self.X_test = self.scale_features(self.X_train, self.X_test)
        
        # SMOTE (optional)
        if apply_smote:
            self.X_train, self.y_train = self.apply_smote(
                self.X_train, self.y_train, 
                sampling_strategy=smote_ratio
            )
        
        return {
            'X_train': self.X_train,
            'X_test': self.X_test,
            'y_train': self.y_train,
            'y_test': self.y_test
        }


def get_class_weights(y_train):
    """Calculate class weights for imbalanced data."""
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    return dict(zip(classes, weights))
