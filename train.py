"""
Simple Training Script for Hybrid Fraud Detection System

Run this script to train the complete hybrid model on synthetic data.

Usage:
    python train.py
"""

import torch
import numpy as np
from config import Config
from src.utils.data_generator import SyntheticFraudDataGenerator
from src.data.preprocessing import DataPreprocessor
from src.training.trainer import HybridTrainer
from src.evaluation.metrics import FraudMetrics
from src.utils.inference import FraudDetectionInference


def main():
    print("="*70)
    print("Hybrid Fraud Detection System - Training Pipeline")
    print("="*70)

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Set random seeds
    np.random.seed(Config.RANDOM_SEED)
    torch.manual_seed(Config.RANDOM_SEED)

    # ==================== STEP 1: Generate Data ====================
    print("\n" + "="*70)
    print("STEP 1: Generating Synthetic Transaction Data")
    print("="*70)

    data_gen = SyntheticFraudDataGenerator(random_seed=Config.RANDOM_SEED)
    sequences, tabular_features, labels, raw_df = data_gen.generate_dataset(
        n_users=1000,
        n_transactions=50000,
        fraud_ratio=Config.FRAUD_RATIO,
        sequence_length=Config.SEQUENCE_LENGTH
    )

    print(f"\nDataset Statistics:")
    print(f"  Total Samples: {len(sequences)}")
    print(f"  Fraud Samples: {labels.sum()} ({labels.mean()*100:.2f}%)")
    print(f"  Legitimate Samples: {(labels == 0).sum()} ({(labels == 0).mean()*100:.2f}%)")

    # ==================== STEP 2: Preprocess Data ====================
    print("\n" + "="*70)
    print("STEP 2: Preprocessing and Splitting Data")
    print("="*70)

    preprocessor = DataPreprocessor(sequence_length=Config.SEQUENCE_LENGTH)
    sequences_norm, tabular_norm, labels = preprocessor.fit_transform(
        sequences, tabular_features, labels
    )

    data_splits = preprocessor.split_data(
        sequences_norm,
        tabular_norm,
        labels,
        test_size=Config.TEST_SIZE,
        val_size=Config.VAL_SIZE,
        random_state=Config.RANDOM_SEED
    )

    print(f"\nData Splits:")
    print(f"  Train: {len(data_splits['train']['labels'])} samples")
    print(f"  Val:   {len(data_splits['val']['labels'])} samples")
    print(f"  Test:  {len(data_splits['test']['labels'])} samples")

    # ==================== STEP 3: Train Model ====================
    print("\n" + "="*70)
    print("STEP 3: Training Hybrid Model")
    print("="*70)

    trainer = HybridTrainer(config=Config, device=device)
    hybrid_model = trainer.train_complete_pipeline(
        data_splits=data_splits,
        use_smote=True,
        verbose=True
    )

    # ==================== STEP 4: Evaluate ====================
    print("\n" + "="*70)
    print("STEP 4: Evaluating Model on Test Set")
    print("="*70)

    test_probas = hybrid_model.predict_proba(
        data_splits['test']['sequences'],
        data_splits['test']['tabular']
    )

    test_preds = (test_probas[:, 1] >= 0.5).astype(int)
    test_labels = data_splits['test']['labels']

    metrics = FraudMetrics.calculate_all_metrics(
        test_labels,
        test_preds,
        test_probas[:, 1]
    )

    FraudMetrics.print_metrics(metrics, title="Test Set Performance")

    # Find optimal threshold
    optimal_threshold, optimal_f1 = FraudMetrics.find_optimal_threshold(
        test_labels,
        test_probas[:, 1],
        metric='f1'
    )

    print(f"\nOptimal Threshold (F1): {optimal_threshold:.3f}")
    print(f"Optimal F1-Score: {optimal_f1:.4f}")

    # Re-evaluate with optimal threshold
    test_preds_optimal = (test_probas[:, 1] >= optimal_threshold).astype(int)
    metrics_optimal = FraudMetrics.calculate_all_metrics(
        test_labels,
        test_preds_optimal,
        test_probas[:, 1]
    )

    FraudMetrics.print_metrics(metrics_optimal, title="Test Set (Optimal Threshold)")

    # ==================== STEP 5: Save Models ====================
    print("\n" + "="*70)
    print("STEP 5: Saving Models")
    print("="*70)

    trainer.save_models('models/hybrid_fraud_detector')
    preprocessor.save('models/preprocessor.pkl')

    print("\nModels saved successfully!")

    # ==================== STEP 6: Inference Demo ====================
    print("\n" + "="*70)
    print("STEP 6: Real-time Inference Demo")
    print("="*70)

    inference_pipeline = FraudDetectionInference(
        hybrid_model=hybrid_model,
        preprocessor=preprocessor,
        threshold=optimal_threshold,
        log_predictions=False
    )

    # Test on a few samples
    print("\nTesting on sample transactions:")
    for i in range(min(5, len(data_splits['test']['sequences']))):
        sample_sequence = data_splits['test']['sequences'][i]
        sample_tabular = data_splits['test']['tabular'][i]
        true_label = data_splits['test']['labels'][i]

        result = inference_pipeline.predict_single_transaction(
            sample_sequence,
            sample_tabular
        )

        print(f"\nTransaction {i+1}:")
        print(f"  Predicted: {'FRAUD' if result['is_fraud'] else 'LEGITIMATE'}")
        print(f"  Actual:    {'FRAUD' if true_label == 1 else 'LEGITIMATE'}")
        print(f"  Probability: {result['fraud_probability']:.4f}")
        print(f"  Risk Level: {result['risk_level']}")
        print(f"  Inference Time: {result['inference_time_ms']:.2f} ms")

    # Benchmark latency
    print("\n" + "="*70)
    print("Benchmarking Inference Latency")
    print("="*70)

    latency_stats = inference_pipeline.benchmark_latency(
        data_splits['test']['sequences'][:100],
        data_splits['test']['tabular'][:100],
        n_runs=100
    )

    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print("\nKey Results:")
    print(f"  Precision: {metrics_optimal['precision']:.4f}")
    print(f"  Recall:    {metrics_optimal['recall']:.4f}")
    print(f"  F1-Score:  {metrics_optimal['f1_score']:.4f}")
    print(f"  ROC-AUC:   {metrics_optimal['roc_auc']:.4f}")
    print(f"  PR-AUC:    {metrics_optimal['pr_auc']:.4f}")
    print(f"\n  Avg Inference Time: {latency_stats['mean_ms']:.2f} ms")
    print("\nModels saved to: models/hybrid_fraud_detector/")
    print("="*70)


if __name__ == "__main__":
    main()
