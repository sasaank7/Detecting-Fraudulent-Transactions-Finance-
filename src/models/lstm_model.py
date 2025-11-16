"""
LSTM Model for Sequential Transaction Pattern Learning
Extracts deep embeddings from user transaction sequences
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class FraudLSTM(nn.Module):
    """
    LSTM-based sequence encoder for transaction history

    Architecture:
        Input → LSTM(64) → LSTM(32) → Dense(128) → Embedding
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim_1: int = 64,
        hidden_dim_2: int = 32,
        embedding_dim: int = 128,
        dropout: float = 0.2
    ):
        """
        Args:
            input_dim: Number of features per transaction
            hidden_dim_1: First LSTM layer hidden size
            hidden_dim_2: Second LSTM layer hidden size
            embedding_dim: Output embedding dimension
            dropout: Dropout rate
        """
        super(FraudLSTM, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim_1 = hidden_dim_1
        self.hidden_dim_2 = hidden_dim_2
        self.embedding_dim = embedding_dim

        # First LSTM layer
        self.lstm1 = nn.LSTM(
            input_dim,
            hidden_dim_1,
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )

        # Second LSTM layer
        self.lstm2 = nn.LSTM(
            hidden_dim_1,
            hidden_dim_2,
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )

        # Dropout layers
        self.dropout = nn.Dropout(dropout)

        # Fully connected layer for embedding
        self.fc = nn.Linear(hidden_dim_2, embedding_dim)

        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(embedding_dim)

        # Activation
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)

        Returns:
            Embedding tensor of shape (batch_size, embedding_dim)
        """
        # LSTM layers
        out, _ = self.lstm1(x)
        out = self.dropout(out)

        out, _ = self.lstm2(out)

        # Take the output from the last time step
        out = out[:, -1, :]

        # Fully connected layer
        out = self.fc(out)
        out = self.batch_norm(out)
        out = self.relu(out)

        return out

    def extract_embeddings(self, sequences: np.ndarray, device: str = 'cpu') -> np.ndarray:
        """
        Extract embeddings from sequences (inference mode)

        Args:
            sequences: numpy array of shape (n_samples, seq_length, n_features)
            device: 'cpu' or 'cuda'

        Returns:
            Embeddings as numpy array of shape (n_samples, embedding_dim)
        """
        self.eval()
        with torch.no_grad():
            x = torch.tensor(sequences, dtype=torch.float32).to(device)
            embeddings = self.forward(x)
            return embeddings.cpu().numpy()


class LSTMTrainer:
    """Trainer for LSTM model with auxiliary classification task"""

    def __init__(
        self,
        model: FraudLSTM,
        learning_rate: float = 0.001,
        device: str = 'cpu'
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.BCEWithLogitsLoss()

        # Add classifier head for pre-training
        self.classifier = nn.Linear(model.embedding_dim, 1).to(device)

    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        epoch: int
    ) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch_idx, (sequences, labels) in enumerate(train_loader):
            sequences = sequences.to(self.device)
            labels = labels.to(self.device).float().unsqueeze(1)

            # Forward pass
            embeddings = self.model(sequences)
            outputs = self.classifier(embeddings)

            # Compute loss
            loss = self.criterion(outputs, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    def validate(self, val_loader: torch.utils.data.DataLoader) -> Tuple[float, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences = sequences.to(self.device)
                labels = labels.to(self.device).float().unsqueeze(1)

                embeddings = self.model(sequences)
                outputs = self.classifier(embeddings)

                loss = self.criterion(outputs, labels)
                total_loss += loss.item()

                predictions = (torch.sigmoid(outputs) > 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total

        return avg_loss, accuracy

    def save_model(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'classifier_state_dict': self.classifier.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)

    def load_model(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.classifier.load_state_dict(checkpoint['classifier_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
