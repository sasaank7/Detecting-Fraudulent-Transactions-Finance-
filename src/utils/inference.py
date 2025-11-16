"""
Real-time Fraud Detection Inference Pipeline
Optimized for low-latency production use
"""

import numpy as np
import torch
import time
from typing import Dict, List, Tuple
import logging

from ..models.hybrid_model import HybridFraudDetector
from ..data.preprocessing import DataPreprocessor


class FraudDetectionInference:
    """
    Real-time inference pipeline for fraud detection

    Optimized for production deployment with <30ms latency
    """

    def __init__(
        self,
        hybrid_model: HybridFraudDetector,
        preprocessor: DataPreprocessor,
        threshold: float = 0.5,
        log_predictions: bool = True
    ):
        """
        Args:
            hybrid_model: Trained hybrid model
            preprocessor: Fitted data preprocessor
            threshold: Classification threshold
            log_predictions: Whether to log predictions
        """
        self.model = hybrid_model
        self.preprocessor = preprocessor
        self.threshold = threshold
        self.log_predictions = log_predictions

        # Set to eval mode
        self.model.lstm_model.eval()

        # Setup logging
        if log_predictions:
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )
            self.logger = logging.getLogger(__name__)

    def predict_single_transaction(
        self,
        transaction_sequence: np.ndarray,
        tabular_features: np.ndarray
    ) -> Dict:
        """
        Predict fraud for a single transaction

        Args:
            transaction_sequence: Shape (sequence_length, n_features)
            tabular_features: Shape (n_tabular_features,)

        Returns:
            Dict with prediction results and metadata
        """
        start_time = time.time()

        # Reshape for batch processing
        sequence_batch = transaction_sequence.reshape(1, *transaction_sequence.shape)
        tabular_batch = tabular_features.reshape(1, -1)

        # Preprocess
        sequence_batch, tabular_batch = self.preprocessor.transform(
            sequence_batch,
            tabular_batch
        )

        # Predict
        probabilities = self.model.predict_proba(sequence_batch, tabular_batch)
        fraud_probability = probabilities[0, 1]

        # Make decision
        is_fraud = 1 if fraud_probability >= self.threshold else 0

        # Calculate inference time
        inference_time = (time.time() - start_time) * 1000  # ms

        result = {
            'is_fraud': bool(is_fraud),
            'fraud_probability': float(fraud_probability),
            'inference_time_ms': round(inference_time, 2),
            'risk_level': self._get_risk_level(fraud_probability)
        }

        # Log prediction
        if self.log_predictions:
            self.logger.info(
                f"Prediction: {result['is_fraud']} | "
                f"Probability: {result['fraud_probability']:.4f} | "
                f"Time: {result['inference_time_ms']:.2f}ms"
            )

        return result

    def predict_batch(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray
    ) -> List[Dict]:
        """
        Predict fraud for a batch of transactions

        Args:
            sequences: Shape (batch_size, sequence_length, n_features)
            tabular_features: Shape (batch_size, n_tabular_features)

        Returns:
            List of prediction dictionaries
        """
        start_time = time.time()

        # Preprocess
        sequences, tabular_features = self.preprocessor.transform(
            sequences,
            tabular_features
        )

        # Predict
        probabilities = self.model.predict_proba(sequences, tabular_features)
        predictions = (probabilities[:, 1] >= self.threshold).astype(int)

        # Calculate inference time
        total_time = (time.time() - start_time) * 1000
        avg_time = total_time / len(sequences)

        results = []
        for i in range(len(sequences)):
            result = {
                'is_fraud': bool(predictions[i]),
                'fraud_probability': float(probabilities[i, 1]),
                'inference_time_ms': round(avg_time, 2),
                'risk_level': self._get_risk_level(probabilities[i, 1])
            }
            results.append(result)

        if self.log_predictions:
            self.logger.info(
                f"Batch prediction: {len(sequences)} transactions | "
                f"Avg time: {avg_time:.2f}ms | "
                f"Fraud detected: {predictions.sum()}"
            )

        return results

    def _get_risk_level(self, probability: float) -> str:
        """Categorize risk level based on probability"""
        if probability < 0.3:
            return 'LOW'
        elif probability < 0.6:
            return 'MEDIUM'
        elif probability < 0.8:
            return 'HIGH'
        else:
            return 'CRITICAL'

    def get_model_info(self) -> Dict:
        """Get model metadata and configuration"""
        return {
            'model_type': 'Hybrid LSTM + XGBoost',
            'threshold': self.threshold,
            'embedding_dim': self.model.lstm_model.embedding_dim,
            'sequence_length': self.preprocessor.sequence_length,
            'device': self.model.device
        }

    def set_threshold(self, threshold: float):
        """Update classification threshold"""
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")

        self.threshold = threshold

        if self.log_predictions:
            self.logger.info(f"Threshold updated to {threshold}")

    def benchmark_latency(
        self,
        sequences: np.ndarray,
        tabular_features: np.ndarray,
        n_runs: int = 100
    ) -> Dict:
        """
        Benchmark inference latency

        Args:
            sequences: Sample sequences for benchmarking
            tabular_features: Sample tabular features
            n_runs: Number of benchmark runs

        Returns:
            Latency statistics
        """
        print(f"Benchmarking latency over {n_runs} runs...")

        latencies = []

        for _ in range(n_runs):
            start = time.time()
            _ = self.model.predict_proba(sequences, tabular_features)
            latency = (time.time() - start) * 1000
            latencies.append(latency)

        latencies = np.array(latencies)

        stats = {
            'mean_ms': float(np.mean(latencies)),
            'median_ms': float(np.median(latencies)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies))
        }

        print("\nLatency Statistics:")
        print(f"  Mean:   {stats['mean_ms']:.2f} ms")
        print(f"  Median: {stats['median_ms']:.2f} ms")
        print(f"  P95:    {stats['p95_ms']:.2f} ms")
        print(f"  P99:    {stats['p99_ms']:.2f} ms")

        return stats
