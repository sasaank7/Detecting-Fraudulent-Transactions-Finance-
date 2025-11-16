"""
Hybrid Fraud Detection Model
Combines LSTM embeddings with XGBoost for final classification
"""

import numpy as np
import torch
import xgboost as xgb
from typing import Dict, Tuple, Optional
import joblib
import os

from .lstm_model import FraudLSTM


class HybridFraudDetector:
    """
    Hybrid model combining:
    1. LSTM for sequential pattern learning
    2. XGBoost for final classification with LSTM embeddings + engineered features
    """

    def __init__(
        self,
        lstm_model: FraudLSTM,
        xgb_params: Dict,
        device: str = 'cpu'
    ):
        """
        Args:
            lstm_model: Pre-trained LSTM model
            xgb_params: XGBoost parameters
            device: 'cpu' or 'cuda'
        """
        self.lstm_model = lstm_model
        self.xgb_model = xgb.XGBClassifier(**xgb_params)
        self.device = device
        self.is_fitted = False

    def extract_deep_features(
        self,
        sequences: np.ndarray
    ) -> np.ndarray:
        """
        Extract deep embeddings from transaction sequences

        Args:
            sequences: Shape (n_samples, seq_length, n_features)

        Returns:
            Deep embeddings of shape (n_samples, embedding_dim)
        """
        self.lstm_model.eval()
        return self.lstm_model.extract_embeddings(sequences, device=self.device)

    def combine_features(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray
    ) -> np.ndarray:
        """
        Combine LSTM embeddings with engineered tabular features

        Args:
            sequences: Shape (n_samples, seq_length, n_features)
            tabular_features: Shape (n_samples, n_tabular_features)

        Returns:
            Combined features of shape (n_samples, embedding_dim + n_tabular_features)
        """
        # Extract deep embeddings
        deep_embeddings = self.extract_deep_features(sequences)

        # Concatenate with tabular features
        combined = np.hstack([deep_embeddings, tabular_features])

        return combined

    def fit(
        self,
        train_sequences: np.ndarray,
        train_tabular: np.ndarray,
        train_labels: np.ndarray,
        val_sequences: Optional[np.ndarray] = None,
        val_tabular: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
        verbose: bool = True
    ):
        """
        Train the XGBoost classifier on combined features

        Args:
            train_sequences: Training sequences
            train_tabular: Training tabular features
            train_labels: Training labels
            val_sequences: Validation sequences (optional)
            val_tabular: Validation tabular features (optional)
            val_labels: Validation labels (optional)
            verbose: Print training progress
        """
        # Combine features
        X_train_combined = self.combine_features(train_sequences, train_tabular)

        # Prepare validation set if provided
        eval_set = None
        if val_sequences is not None and val_tabular is not None:
            X_val_combined = self.combine_features(val_sequences, val_tabular)
            eval_set = [(X_val_combined, val_labels)]

        # Train XGBoost
        self.xgb_model.fit(
            X_train_combined,
            train_labels,
            eval_set=eval_set,
            verbose=verbose
        )

        self.is_fitted = True

    def predict_proba(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray
    ) -> np.ndarray:
        """
        Predict fraud probabilities

        Args:
            sequences: Shape (n_samples, seq_length, n_features)
            tabular_features: Shape (n_samples, n_tabular_features)

        Returns:
            Fraud probabilities of shape (n_samples, 2)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_combined = self.combine_features(sequences, tabular_features)
        return self.xgb_model.predict_proba(X_combined)

    def predict(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Predict fraud labels

        Args:
            sequences: Shape (n_samples, seq_length, n_features)
            tabular_features: Shape (n_samples, n_tabular_features)
            threshold: Classification threshold

        Returns:
            Binary predictions (0 or 1)
        """
        probas = self.predict_proba(sequences, tabular_features)
        return (probas[:, 1] >= threshold).astype(int)

    def get_feature_importance(self) -> Dict:
        """Get XGBoost feature importance"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        importance = self.xgb_model.feature_importances_
        return {
            'importance': importance,
            'n_deep_features': self.lstm_model.embedding_dim
        }

    def save(self, save_dir: str):
        """
        Save the hybrid model

        Args:
            save_dir: Directory to save model components
        """
        os.makedirs(save_dir, exist_ok=True)

        # Save LSTM model
        lstm_path = os.path.join(save_dir, 'lstm_model.pt')
        torch.save(self.lstm_model.state_dict(), lstm_path)

        # Save XGBoost model
        xgb_path = os.path.join(save_dir, 'xgboost_model.json')
        self.xgb_model.save_model(xgb_path)

        # Save metadata
        metadata = {
            'input_dim': self.lstm_model.input_dim,
            'hidden_dim_1': self.lstm_model.hidden_dim_1,
            'hidden_dim_2': self.lstm_model.hidden_dim_2,
            'embedding_dim': self.lstm_model.embedding_dim,
            'is_fitted': self.is_fitted,
            'device': self.device
        }
        joblib.dump(metadata, os.path.join(save_dir, 'metadata.pkl'))

        print(f"Model saved to {save_dir}")

    def load(self, save_dir: str):
        """
        Load the hybrid model

        Args:
            save_dir: Directory containing saved model components
        """
        # Load metadata
        metadata = joblib.load(os.path.join(save_dir, 'metadata.pkl'))

        # Load LSTM model
        self.lstm_model.load_state_dict(
            torch.load(os.path.join(save_dir, 'lstm_model.pt'),
                      map_location=self.device)
        )

        # Load XGBoost model
        self.xgb_model.load_model(os.path.join(save_dir, 'xgboost_model.json'))

        self.is_fitted = metadata['is_fitted']
        print(f"Model loaded from {save_dir}")
