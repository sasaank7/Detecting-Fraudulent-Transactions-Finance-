"""
Data Preprocessing Module
Handles normalization, encoding, sequence padding, and train-test splitting
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict
import joblib
import os


class DataPreprocessor:
    """Preprocesses transaction data for the hybrid fraud detection model"""

    def __init__(self, sequence_length: int = 20):
        self.sequence_length = sequence_length
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_fitted = False

    def fit_transform(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray,
        labels: np.ndarray,
        categorical_indices: list = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit preprocessors and transform data

        Args:
            sequences: Shape (n_samples, sequence_length, n_features)
            tabular_features: Shape (n_samples, n_tabular_features)
            labels: Shape (n_samples,)
            categorical_indices: List of indices for categorical features in sequences

        Returns:
            Preprocessed sequences, tabular features, labels
        """
        # Normalize tabular features
        tabular_features = self.scaler.fit_transform(tabular_features)

        # Normalize sequences
        n_samples, seq_len, n_features = sequences.shape
        sequences_reshaped = sequences.reshape(-1, n_features)
        sequences_normalized = self.scaler.fit_transform(sequences_reshaped)
        sequences = sequences_normalized.reshape(n_samples, seq_len, n_features)

        # Pad sequences if needed
        sequences = self._pad_sequences(sequences)

        self.is_fitted = True

        return sequences, tabular_features, labels

    def transform(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transform new data using fitted preprocessors"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")

        # Normalize tabular features
        tabular_features = self.scaler.transform(tabular_features)

        # Normalize sequences
        n_samples, seq_len, n_features = sequences.shape
        sequences_reshaped = sequences.reshape(-1, n_features)
        sequences_normalized = self.scaler.transform(sequences_reshaped)
        sequences = sequences_normalized.reshape(n_samples, seq_len, n_features)

        # Pad sequences
        sequences = self._pad_sequences(sequences)

        return sequences, tabular_features

    def _pad_sequences(self, sequences: np.ndarray) -> np.ndarray:
        """Pad or truncate sequences to fixed length"""
        n_samples, seq_len, n_features = sequences.shape

        if seq_len < self.sequence_length:
            # Pad with zeros
            padding = np.zeros((n_samples, self.sequence_length - seq_len, n_features))
            sequences = np.concatenate([padding, sequences], axis=1)
        elif seq_len > self.sequence_length:
            # Truncate to most recent transactions
            sequences = sequences[:, -self.sequence_length:, :]

        return sequences

    def split_data(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray,
        labels: np.ndarray,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42
    ) -> Dict:
        """
        Split data into train, validation, and test sets

        Returns:
            Dictionary with train, val, test splits
        """
        # First split: train+val vs test
        X_seq_temp, X_seq_test, X_tab_temp, X_tab_test, y_temp, y_test = train_test_split(
            sequences, tabular_features, labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels
        )

        # Second split: train vs val
        val_ratio = val_size / (1 - test_size)
        X_seq_train, X_seq_val, X_tab_train, X_tab_val, y_train, y_val = train_test_split(
            X_seq_temp, X_tab_temp, y_temp,
            test_size=val_ratio,
            random_state=random_state,
            stratify=y_temp
        )

        return {
            'train': {
                'sequences': X_seq_train,
                'tabular': X_tab_train,
                'labels': y_train
            },
            'val': {
                'sequences': X_seq_val,
                'tabular': X_tab_val,
                'labels': y_val
            },
            'test': {
                'sequences': X_seq_test,
                'tabular': X_tab_test,
                'labels': y_test
            }
        }

    def save(self, path: str):
        """Save preprocessor to disk"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'sequence_length': self.sequence_length,
            'is_fitted': self.is_fitted
        }, path)

    def load(self, path: str):
        """Load preprocessor from disk"""
        data = joblib.load(path)
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.sequence_length = data['sequence_length']
        self.is_fitted = data['is_fitted']
