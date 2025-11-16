"""
Complete Training Pipeline for Hybrid Fraud Detection System
Handles LSTM pre-training and XGBoost final training
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from imblearn.over_sampling import SMOTE
from typing import Dict, Optional, Tuple
import os
from tqdm import tqdm

from ..models.lstm_model import FraudLSTM, LSTMTrainer
from ..models.hybrid_model import HybridFraudDetector


class HybridTrainer:
    """Complete training pipeline for the hybrid model"""

    def __init__(
        self,
        config,
        device: str = 'cpu'
    ):
        """
        Args:
            config: Configuration object
            device: 'cpu' or 'cuda'
        """
        self.config = config
        self.device = device
        self.lstm_model = None
        self.hybrid_model = None
        self.best_val_loss = float('inf')
        self.patience_counter = 0

    def train_lstm(
        self,
        train_data: Dict,
        val_data: Dict,
        verbose: bool = True
    ) -> FraudLSTM:
        """
        Pre-train LSTM model for sequence embedding

        Args:
            train_data: Dict with 'sequences' and 'labels'
            val_data: Dict with 'sequences' and 'labels'
            verbose: Print training progress

        Returns:
            Trained LSTM model
        """
        if verbose:
            print("\n" + "="*50)
            print("STEP 1: Training LSTM for Sequence Embeddings")
            print("="*50)

        # Initialize LSTM model
        self.lstm_model = FraudLSTM(
            input_dim=self.config.NUM_SEQUENCE_FEATURES,
            hidden_dim_1=self.config.LSTM_HIDDEN_DIM_1,
            hidden_dim_2=self.config.LSTM_HIDDEN_DIM_2,
            embedding_dim=self.config.EMBEDDING_DIM,
            dropout=self.config.LSTM_DROPOUT
        )

        # Create data loaders
        train_loader = self._create_dataloader(
            train_data['sequences'],
            train_data['labels'],
            batch_size=self.config.BATCH_SIZE,
            shuffle=True
        )

        val_loader = self._create_dataloader(
            val_data['sequences'],
            val_data['labels'],
            batch_size=self.config.BATCH_SIZE,
            shuffle=False
        )

        # Initialize trainer
        trainer = LSTMTrainer(
            self.lstm_model,
            learning_rate=self.config.LSTM_LEARNING_RATE,
            device=self.device
        )

        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(self.config.LSTM_EPOCHS):
            # Train
            train_loss = trainer.train_epoch(train_loader, epoch)

            # Validate
            val_loss, val_acc = trainer.validate(val_loader)

            if verbose:
                print(f"Epoch {epoch+1}/{self.config.LSTM_EPOCHS} - "
                      f"Train Loss: {train_loss:.4f} - "
                      f"Val Loss: {val_loss:.4f} - "
                      f"Val Acc: {val_acc:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                os.makedirs(self.config.MODEL_DIR, exist_ok=True)
                trainer.save_model(
                    os.path.join(self.config.MODEL_DIR, 'best_lstm.pt')
                )
            else:
                patience_counter += 1

            if patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                break

        # Load best model
        trainer.load_model(os.path.join(self.config.MODEL_DIR, 'best_lstm.pt'))

        if verbose:
            print(f"\nLSTM Training Complete - Best Val Loss: {best_val_loss:.4f}\n")

        return self.lstm_model

    def train_hybrid(
        self,
        train_data: Dict,
        val_data: Dict,
        use_smote: bool = True,
        verbose: bool = True
    ) -> HybridFraudDetector:
        """
        Train the complete hybrid model (LSTM + XGBoost)

        Args:
            train_data: Dict with 'sequences', 'tabular', 'labels'
            val_data: Dict with 'sequences', 'tabular', 'labels'
            use_smote: Apply SMOTE to handle class imbalance
            verbose: Print training progress

        Returns:
            Trained hybrid model
        """
        if self.lstm_model is None:
            raise ValueError("LSTM model must be trained first")

        if verbose:
            print("\n" + "="*50)
            print("STEP 2: Training Hybrid Model (LSTM + XGBoost)")
            print("="*50)

        # Handle class imbalance with SMOTE
        train_sequences = train_data['sequences']
        train_tabular = train_data['tabular']
        train_labels = train_data['labels']

        if use_smote and self.config.USE_SMOTE:
            if verbose:
                print("\nApplying SMOTE for class balancing...")

            # Extract LSTM embeddings first
            self.lstm_model.eval()
            with torch.no_grad():
                train_embeddings = self.lstm_model.extract_embeddings(
                    train_sequences,
                    device=self.device
                )

            # Combine embeddings with tabular features
            X_combined = np.hstack([train_embeddings, train_tabular])

            # Apply SMOTE
            smote = SMOTE(
                k_neighbors=self.config.SMOTE_K_NEIGHBORS,
                random_state=self.config.RANDOM_SEED
            )

            X_resampled, y_resampled = smote.fit_resample(X_combined, train_labels)

            if verbose:
                original_fraud = train_labels.sum()
                resampled_fraud = y_resampled.sum()
                print(f"Original fraud samples: {original_fraud}")
                print(f"After SMOTE fraud samples: {resampled_fraud}")

            # Split back into embeddings and tabular
            train_embeddings = X_resampled[:, :self.config.EMBEDDING_DIM]
            train_tabular = X_resampled[:, self.config.EMBEDDING_DIM:]

            # For hybrid model, we need to handle this differently
            # We'll train XGBoost on the resampled combined features
            train_sequences_for_hybrid = train_sequences
            train_tabular_for_hybrid = train_tabular
            train_labels_for_hybrid = train_labels

        else:
            train_sequences_for_hybrid = train_sequences
            train_tabular_for_hybrid = train_tabular
            train_labels_for_hybrid = train_labels

        # Calculate scale_pos_weight for XGBoost
        n_negative = (train_labels_for_hybrid == 0).sum()
        n_positive = (train_labels_for_hybrid == 1).sum()
        scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1

        if verbose:
            print(f"\nXGBoost scale_pos_weight: {scale_pos_weight:.2f}")

        # Get XGBoost parameters
        xgb_params = self.config.get_xgb_params(scale_pos_weight)

        # Initialize hybrid model
        self.hybrid_model = HybridFraudDetector(
            lstm_model=self.lstm_model,
            xgb_params=xgb_params,
            device=self.device
        )

        # Train hybrid model
        if verbose:
            print("\nTraining XGBoost classifier...")

        self.hybrid_model.fit(
            train_sequences_for_hybrid,
            train_tabular_for_hybrid,
            train_labels_for_hybrid,
            val_sequences=val_data['sequences'],
            val_tabular=val_data['tabular'],
            val_labels=val_data['labels'],
            verbose=verbose
        )

        if verbose:
            print("\nHybrid Model Training Complete!\n")

        return self.hybrid_model

    def train_complete_pipeline(
        self,
        data_splits: Dict,
        use_smote: bool = True,
        verbose: bool = True
    ) -> HybridFraudDetector:
        """
        Train the complete pipeline: LSTM + Hybrid

        Args:
            data_splits: Dict with 'train', 'val', 'test' splits
            use_smote: Apply SMOTE for class balancing
            verbose: Print progress

        Returns:
            Trained hybrid model
        """
        # Step 1: Train LSTM
        self.train_lstm(
            train_data=data_splits['train'],
            val_data=data_splits['val'],
            verbose=verbose
        )

        # Step 2: Train Hybrid Model
        self.train_hybrid(
            train_data=data_splits['train'],
            val_data=data_splits['val'],
            use_smote=use_smote,
            verbose=verbose
        )

        return self.hybrid_model

    def _create_dataloader(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool = True
    ) -> DataLoader:
        """Create PyTorch DataLoader"""
        dataset = TensorDataset(
            torch.tensor(sequences, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long)
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0
        )

    def save_models(self, save_dir: str):
        """Save all trained models"""
        if self.hybrid_model is not None:
            self.hybrid_model.save(save_dir)
            print(f"Models saved to {save_dir}")
        else:
            print("No trained model to save")

    def load_models(self, save_dir: str):
        """Load trained models"""
        # Load LSTM first
        self.lstm_model = FraudLSTM(
            input_dim=self.config.NUM_SEQUENCE_FEATURES,
            hidden_dim_1=self.config.LSTM_HIDDEN_DIM_1,
            hidden_dim_2=self.config.LSTM_HIDDEN_DIM_2,
            embedding_dim=self.config.EMBEDDING_DIM,
            dropout=self.config.LSTM_DROPOUT
        )

        # Initialize and load hybrid model
        xgb_params = self.config.get_xgb_params(scale_pos_weight=1.0)
        self.hybrid_model = HybridFraudDetector(
            lstm_model=self.lstm_model,
            xgb_params=xgb_params,
            device=self.device
        )

        self.hybrid_model.load(save_dir)
        print(f"Models loaded from {save_dir}")
