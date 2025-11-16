"""
Synthetic Fraud Data Generator
Generates realistic transaction data for testing and demonstration
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple
import random


class SyntheticFraudDataGenerator:
    """Generates synthetic transaction data with realistic fraud patterns"""

    def __init__(self, random_seed: int = 42):
        """
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        random.seed(random_seed)

        # Merchant categories
        self.merchant_categories = [
            'Grocery', 'Restaurant', 'Gas Station', 'Online Shopping',
            'Electronics', 'Entertainment', 'Travel', 'Healthcare',
            'Utilities', 'Retail', 'Subscription', 'Insurance'
        ]

        # Device types
        self.device_types = ['Mobile', 'Desktop', 'Tablet', 'POS Terminal']

        # Countries
        self.countries = ['US', 'UK', 'CA', 'AU', 'DE', 'FR', 'JP', 'IN']

    def generate_dataset(
        self,
        n_users: int = 1000,
        n_transactions: int = 50000,
        fraud_ratio: float = 0.005,
        sequence_length: int = 20
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Generate complete dataset

        Args:
            n_users: Number of unique users
            n_transactions: Total number of transactions
            fraud_ratio: Ratio of fraudulent transactions
            sequence_length: Number of historical transactions per sample

        Returns:
            (sequences, tabular_features, labels, raw_dataframe)
        """
        print(f"Generating {n_transactions} transactions for {n_users} users...")

        # Generate raw transaction data
        df = self._generate_raw_transactions(n_users, n_transactions, fraud_ratio)

        # Sort by user and timestamp
        df = df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)

        # Create sequences and features
        sequences, tabular_features, labels = self._create_sequences_and_features(
            df, sequence_length
        )

        print(f"Generated {len(sequences)} samples")
        print(f"Fraud rate: {labels.mean()*100:.2f}%")

        return sequences, tabular_features, labels, df

    def _generate_raw_transactions(
        self,
        n_users: int,
        n_transactions: int,
        fraud_ratio: float
    ) -> pd.DataFrame:
        """Generate raw transaction DataFrame"""
        transactions = []

        # User profiles
        user_countries = {i: random.choice(self.countries) for i in range(n_users)}
        user_avg_amounts = {i: np.random.lognormal(3.5, 0.8) for i in range(n_users)}

        start_date = datetime.now() - timedelta(days=365)

        for _ in range(n_transactions):
            user_id = random.randint(0, n_users - 1)

            # Timestamp
            timestamp = start_date + timedelta(
                seconds=random.randint(0, 365 * 24 * 3600)
            )

            # Normal transaction
            is_fraud = 0
            if random.random() < fraud_ratio:
                is_fraud = 1

            # Transaction features
            if is_fraud:
                # Fraudulent transaction patterns
                amount = np.random.lognormal(5.0, 1.2)  # Higher amounts
                merchant_category = random.choice(['Electronics', 'Online Shopping', 'Travel'])
                country = random.choice([c for c in self.countries if c != user_countries[user_id]])
                device_type = random.choice(['Mobile', 'Desktop'])
                hour = random.randint(0, 6)  # Night hours
            else:
                # Normal transaction patterns
                amount = np.random.lognormal(3.5, 0.8) * user_avg_amounts[user_id] / 50
                merchant_category = random.choice(self.merchant_categories)
                country = user_countries[user_id] if random.random() > 0.1 else random.choice(self.countries)
                device_type = random.choice(self.device_types)
                hour = random.randint(6, 23)  # Day hours

            transaction = {
                'user_id': user_id,
                'timestamp': timestamp,
                'amount': max(1.0, amount),
                'merchant_id': random.randint(0, 5000),
                'merchant_category': merchant_category,
                'country': country,
                'latitude': np.random.uniform(-90, 90),
                'longitude': np.random.uniform(-180, 180),
                'device_id': random.randint(0, n_users * 2),
                'device_type': device_type,
                'ip_address': f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}",
                'tx_type': random.choice(['purchase', 'withdrawal', 'transfer']),
                'is_fraud': is_fraud
            }

            transactions.append(transaction)

        df = pd.DataFrame(transactions)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        return df

    def _create_sequences_and_features(
        self,
        df: pd.DataFrame,
        sequence_length: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create sequences and engineered features"""
        sequences_list = []
        tabular_features_list = []
        labels_list = []

        # Group by user
        for user_id, user_df in df.groupby('user_id'):
            user_df = user_df.sort_values('timestamp').reset_index(drop=True)

            # Need at least sequence_length + 1 transactions
            if len(user_df) < sequence_length + 1:
                continue

            for i in range(sequence_length, len(user_df)):
                # Historical sequence (last 'sequence_length' transactions)
                hist_df = user_df.iloc[i-sequence_length:i]

                # Current transaction
                current_tx = user_df.iloc[i]

                # Create sequence features
                sequence = self._create_sequence_features(hist_df)

                # Create tabular features
                tabular = self._create_tabular_features(current_tx, hist_df, user_df.iloc[:i])

                # Label
                label = current_tx['is_fraud']

                sequences_list.append(sequence)
                tabular_features_list.append(tabular)
                labels_list.append(label)

        sequences = np.array(sequences_list)
        tabular_features = np.array(tabular_features_list)
        labels = np.array(labels_list)

        return sequences, tabular_features, labels

    def _create_sequence_features(self, hist_df: pd.DataFrame) -> np.ndarray:
        """Create sequence features from historical transactions"""
        sequence_features = []

        for _, row in hist_df.iterrows():
            features = [
                row['amount'],
                hash(row['tx_type']) % 10,  # Encode transaction type
                hash(row['merchant_category']) % 20,  # Encode merchant category
                0,  # Time since last (placeholder)
                row['latitude'] / 90,  # Normalize
                row['longitude'] / 180,  # Normalize
                hash(row['device_type']) % 5,  # Encode device type
                row['timestamp'].hour / 24,  # Hour of day normalized
                row['timestamp'].dayofweek / 7,  # Day of week normalized
                1 if row['timestamp'].dayofweek >= 5 else 0  # Is weekend
            ]
            sequence_features.append(features)

        return np.array(sequence_features)

    def _create_tabular_features(
        self,
        current_tx,
        hist_df: pd.DataFrame,
        all_hist_df: pd.DataFrame
    ) -> np.ndarray:
        """Create engineered tabular features"""
        # Velocity features
        velocity_1min = 0  # Simplified
        velocity_5min = 0
        velocity_30min = len(hist_df[hist_df['timestamp'] > current_tx['timestamp'] - timedelta(minutes=30)])

        # User behavior
        avg_amount_30d = hist_df['amount'].mean()
        amount_deviation = (current_tx['amount'] - avg_amount_30d) / (avg_amount_30d + 1e-5)
        tx_count_24h = len(all_hist_df[all_hist_df['timestamp'] > current_tx['timestamp'] - timedelta(hours=24)])

        # Risk scores
        user_risk_score = all_hist_df['is_fraud'].mean() if len(all_hist_df) > 0 else 0
        merchant_risk_score = 0  # Simplified

        # Anomaly indicators
        primary_country = all_hist_df['country'].mode()[0] if len(all_hist_df) > 0 else current_tx['country']
        country_mismatch = 1 if current_tx['country'] != primary_country else 0

        ip_change = 1 if len(hist_df) > 0 and current_tx['ip_address'] != hist_df.iloc[-1]['ip_address'] else 0
        new_device = 0  # Simplified
        unusual_merchant = 1 if random.random() > 0.7 else 0

        # Temporal features
        hour_of_day = current_tx['timestamp'].hour / 24
        day_of_week = current_tx['timestamp'].dayofweek / 7
        is_weekend = 1 if current_tx['timestamp'].dayofweek >= 5 else 0
        night_transaction = 1 if current_tx['timestamp'].hour >= 22 or current_tx['timestamp'].hour <= 6 else 0
        time_anomaly = 0  # Simplified

        # Location features
        distance_from_home = np.random.uniform(0, 1000)  # Simplified
        foreign_transaction = country_mismatch

        # Additional features
        user_age_days = (current_tx['timestamp'] - all_hist_df.iloc[0]['timestamp']).days if len(all_hist_df) > 0 else 0
        high_value_flag = 1 if current_tx['amount'] > avg_amount_30d * 3 else 0
        failed_tx_count_24h = 0  # Simplified

        features = [
            velocity_1min, velocity_5min, velocity_30min,
            amount_deviation, user_risk_score, country_mismatch,
            ip_change, time_anomaly, merchant_risk_score,
            avg_amount_30d, tx_count_24h, failed_tx_count_24h,
            distance_from_home, unusual_merchant, high_value_flag,
            night_transaction, foreign_transaction, new_device,
            user_age_days, 0  # card_age_days placeholder
        ]

        return np.array(features, dtype=np.float32)
