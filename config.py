"""
Configuration file for Hybrid Fraud Detection System
"""

class Config:
    """Global configuration for the fraud detection system"""

    # Data Configuration
    SEQUENCE_LENGTH = 20  # Number of historical transactions to use
    RANDOM_SEED = 42

    # Feature Dimensions
    SEQUENCE_FEATURES = [
        'amount', 'tx_type', 'merchant_category', 'time_since_last',
        'latitude', 'longitude', 'device_type', 'hour_of_day',
        'day_of_week', 'is_weekend'
    ]
    NUM_SEQUENCE_FEATURES = len(SEQUENCE_FEATURES)

    # Engineered Features (non-sequential)
    ENGINEERED_FEATURES = [
        'velocity_1min', 'velocity_5min', 'velocity_30min',
        'amount_deviation', 'user_risk_score', 'country_mismatch',
        'ip_change', 'time_anomaly', 'merchant_risk_score',
        'avg_amount_30d', 'tx_count_24h', 'failed_tx_count_24h',
        'distance_from_home', 'unusual_merchant', 'high_value_flag',
        'night_transaction', 'foreign_transaction', 'new_device',
        'user_age_days', 'card_age_days'
    ]
    NUM_ENGINEERED_FEATURES = len(ENGINEERED_FEATURES)

    # LSTM Model Configuration
    LSTM_HIDDEN_DIM_1 = 64
    LSTM_HIDDEN_DIM_2 = 32
    EMBEDDING_DIM = 128
    LSTM_DROPOUT = 0.2

    # XGBoost Configuration
    XGB_MAX_DEPTH = 8
    XGB_LEARNING_RATE = 0.03
    XGB_N_ESTIMATORS = 300
    XGB_SUBSAMPLE = 0.85
    XGB_COLSAMPLE_BYTREE = 0.8
    XGB_MIN_CHILD_WEIGHT = 5
    XGB_GAMMA = 0.1

    # Training Configuration
    BATCH_SIZE = 256
    LSTM_EPOCHS = 50
    LSTM_LEARNING_RATE = 0.001
    EARLY_STOPPING_PATIENCE = 10

    # Class Imbalance Handling
    FRAUD_RATIO = 0.005  # ~0.5% fraud rate (realistic)
    USE_SMOTE = True
    SMOTE_K_NEIGHBORS = 5

    # Evaluation
    TEST_SIZE = 0.2
    VAL_SIZE = 0.1

    # Paths
    MODEL_DIR = 'models/'
    DATA_DIR = 'data/'
    RESULTS_DIR = 'results/'

    @classmethod
    def get_xgb_params(cls, scale_pos_weight):
        """Get XGBoost parameters with calculated scale_pos_weight"""
        return {
            'max_depth': cls.XGB_MAX_DEPTH,
            'learning_rate': cls.XGB_LEARNING_RATE,
            'n_estimators': cls.XGB_N_ESTIMATORS,
            'subsample': cls.XGB_SUBSAMPLE,
            'colsample_bytree': cls.XGB_COLSAMPLE_BYTREE,
            'min_child_weight': cls.XGB_MIN_CHILD_WEIGHT,
            'gamma': cls.XGB_GAMMA,
            'scale_pos_weight': scale_pos_weight,
            'eval_metric': 'auc',
            'random_state': cls.RANDOM_SEED,
            'tree_method': 'hist',
            'use_label_encoder': False
        }
