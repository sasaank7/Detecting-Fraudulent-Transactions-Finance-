"""
Feature Engineering Module
Creates velocity features, risk scores, and anomaly indicators
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from datetime import datetime, timedelta


class FeatureEngineer:
    """Engineers advanced features for fraud detection"""

    def __init__(self):
        self.user_profiles = {}
        self.merchant_risk_scores = {}

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all engineered features

        Expected columns in df:
        - user_id, amount, merchant_id, timestamp, latitude, longitude,
          device_id, country, ip_address, tx_type, is_fraud

        Returns:
            DataFrame with engineered features added
        """
        df = df.copy()

        # Velocity features
        df = self._add_velocity_features(df)

        # User behavior features
        df = self._add_user_behavior_features(df)

        # Risk scores
        df = self._add_risk_scores(df)

        # Anomaly indicators
        df = self._add_anomaly_indicators(df)

        # Temporal features
        df = self._add_temporal_features(df)

        # Location features
        df = self._add_location_features(df)

        return df

    def _add_velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Count transactions in time windows"""
        df = df.sort_values(['user_id', 'timestamp'])

        # Convert timestamp to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Transaction velocity (transactions per time window)
        for window_minutes in [1, 5, 30]:
            window = pd.Timedelta(minutes=window_minutes)
            df[f'velocity_{window_minutes}min'] = df.groupby('user_id')['timestamp'].transform(
                lambda x: x.rolling(window, on='timestamp').count()
            )

        # Transaction count in last 24 hours
        df['tx_count_24h'] = df.groupby('user_id')['timestamp'].transform(
            lambda x: x.rolling(pd.Timedelta(hours=24), on='timestamp').count()
        )

        return df

    def _add_user_behavior_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add user-specific behavioral features"""
        # Average amount for user in last 30 days
        df['avg_amount_30d'] = df.groupby('user_id')['amount'].transform(
            lambda x: x.rolling(30, min_periods=1).mean()
        )

        # Amount deviation from user's average
        df['amount_deviation'] = (
            (df['amount'] - df['avg_amount_30d']) / (df['avg_amount_30d'] + 1e-5)
        )

        # User account age
        df['user_first_tx'] = df.groupby('user_id')['timestamp'].transform('min')
        df['user_age_days'] = (df['timestamp'] - df['user_first_tx']).dt.total_seconds() / 86400

        return df

    def _add_risk_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate risk scores for users and merchants"""
        # User risk score (based on historical fraud rate)
        user_fraud_rate = df.groupby('user_id')['is_fraud'].transform('mean')
        df['user_risk_score'] = user_fraud_rate

        # Merchant risk score
        merchant_fraud_rate = df.groupby('merchant_id')['is_fraud'].transform('mean')
        df['merchant_risk_score'] = merchant_fraud_rate

        # High value transaction flag
        amount_95percentile = df['amount'].quantile(0.95)
        df['high_value_flag'] = (df['amount'] > amount_95percentile).astype(int)

        return df

    def _add_anomaly_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalous behaviors"""
        # Country mismatch (simplified - assumes user has primary country)
        df['primary_country'] = df.groupby('user_id')['country'].transform(
            lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]
        )
        df['country_mismatch'] = (df['country'] != df['primary_country']).astype(int)

        # IP address change
        df['prev_ip'] = df.groupby('user_id')['ip_address'].shift(1)
        df['ip_change'] = (df['ip_address'] != df['prev_ip']).astype(int)
        df['ip_change'] = df['ip_change'].fillna(0).astype(int)

        # New device
        df['device_first_seen'] = df.groupby('device_id')['timestamp'].transform('min')
        df['device_age_hours'] = (df['timestamp'] - df['device_first_seen']).dt.total_seconds() / 3600
        df['new_device'] = (df['device_age_hours'] < 24).astype(int)

        # Unusual merchant for user
        user_merchant_freq = df.groupby(['user_id', 'merchant_id']).size()
        df['merchant_visits'] = df.apply(
            lambda row: user_merchant_freq.get((row['user_id'], row['merchant_id']), 0),
            axis=1
        )
        df['unusual_merchant'] = (df['merchant_visits'] <= 1).astype(int)

        return df

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Night transaction (10 PM - 6 AM)
        df['night_transaction'] = (
            (df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)
        ).astype(int)

        # Time anomaly (transaction at unusual hour for this user)
        user_typical_hours = df.groupby('user_id')['hour_of_day'].transform(
            lambda x: x.mode()[0] if len(x.mode()) > 0 else 12
        )
        df['time_anomaly'] = (
            np.abs(df['hour_of_day'] - user_typical_hours) > 6
        ).astype(int)

        return df

    def _add_location_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add location-based features"""
        # User's home location (mode of locations)
        df['home_lat'] = df.groupby('user_id')['latitude'].transform('median')
        df['home_lon'] = df.groupby('user_id')['longitude'].transform('median')

        # Distance from home (Haversine distance)
        df['distance_from_home'] = self._haversine_distance(
            df['home_lat'], df['home_lon'],
            df['latitude'], df['longitude']
        )

        # Foreign transaction (simplified)
        df['foreign_transaction'] = df['country_mismatch']

        return df

    @staticmethod
    def _haversine_distance(lat1, lon1, lat2, lon2):
        """Calculate Haversine distance between two points"""
        R = 6371  # Earth radius in kilometers

        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))

        return R * c

    def get_feature_names(self) -> List[str]:
        """Return list of all engineered feature names"""
        return [
            'velocity_1min', 'velocity_5min', 'velocity_30min',
            'tx_count_24h', 'avg_amount_30d', 'amount_deviation',
            'user_age_days', 'user_risk_score', 'merchant_risk_score',
            'high_value_flag', 'country_mismatch', 'ip_change',
            'new_device', 'unusual_merchant', 'hour_of_day',
            'day_of_week', 'is_weekend', 'night_transaction',
            'time_anomaly', 'distance_from_home', 'foreign_transaction'
        ]
