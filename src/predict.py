"""
Predictive model for next-day PnL direction using Random Forest and XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

TARGET_LABELS = ['Down', 'Flat', 'Up']
RANDOM_STATE = 42


def prepare_prediction_features(daily):
    """Create feature set for next-day PnL prediction from daily aggregation"""
    df = daily.copy()
    df = df.sort_values(['Account', 'date'])

    # Lag features
    df['prev_day_pnl'] = df.groupby('Account')['daily_pnl'].shift(1)
    df['prev_win_rate'] = df.groupby('Account')['win_rate'].shift(1)
    df['prev_trade_count'] = df.groupby('Account')['trade_count'].shift(1)
    df['prev_long_ratio'] = df.groupby('Account')['long_ratio'].shift(1)
    df['prev_volume'] = df.groupby('Account')['volume'].shift(1)

    # Rolling features (3-day)
    df['pnl_ma3'] = df.groupby('Account')['daily_pnl'].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    df['win_rate_ma3'] = df.groupby('Account')['win_rate'].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )

    df['sentiment_value'] = df['value'] / 100.0

    sentiment_dummies = pd.get_dummies(df['sentiment_broad'], prefix='sentiment')
    df = pd.concat([df, sentiment_dummies], axis=1)

    df = df.dropna()

    feature_cols = [
        'prev_day_pnl', 'prev_win_rate', 'prev_trade_count',
        'prev_long_ratio', 'prev_volume', 'pnl_ma3', 'win_rate_ma3',
        'sentiment_value', 'sentiment_Fear', 'sentiment_Greed', 'sentiment_Neutral'
    ]
    existing_cols = [c for c in feature_cols if c in df.columns]
    return df, existing_cols


TARGET_MAP = {0: 'Down', 1: 'Flat', 2: 'Up'}


def create_target(df):
    """Create target: next-day PnL direction as integer (0=Down, 1=Flat, 2=Up)"""
    labels = pd.cut(
        df['daily_pnl'],
        bins=[-np.inf, -100, 100, np.inf],
        labels=[0, 1, 2]
    )
    labels = labels.fillna(1).astype(int)
    return labels


def train_random_forest(X_train, y_train):
    """Train Random Forest classifier"""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    """Train XGBoost classifier if available"""
    if not HAS_XGBOOST:
        print("XGBoost not installed — skipping")
        return None
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric='mlogloss',
        verbosity=0
    )
    model.fit(X_train, y_train)
    return model


def get_feature_importance(model, feature_cols):
    """Extract feature importance DataFrame"""
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        return importance
    return None


def evaluate_model(model, X_test, y_test):
    """Evaluate model and return metrics"""
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    return y_pred, report, cm


def run_prediction(daily):
    """End-to-end prediction pipeline"""
    print("\n" + "=" * 60)
    print("PREDICTIVE MODEL")
    print("=" * 60)

    df, feature_cols = prepare_prediction_features(daily)
    y = create_target(df)

    print(f"Prediction samples: {len(df)}")
    target_dist = y.map(TARGET_MAP).value_counts()
    print(f"Target distribution:\n{target_dist}")

    X = df[feature_cols]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # Random Forest
    print("\n--- Random Forest ---")
    rf = train_random_forest(X_train_scaled, y_train)
    rf_pred, rf_report, rf_cm = evaluate_model(rf, X_test_scaled, y_test)
    results['random_forest'] = {
        'model': rf,
        'report': rf_report,
        'confusion_matrix': rf_cm,
        'accuracy': rf_report.get('accuracy', 0)
    }
    print(f"Accuracy: {rf_report.get('accuracy', 0):.3f}")
    print(classification_report(y_test, rf_pred, zero_division=0))

    rf_importance = get_feature_importance(rf, feature_cols)
    if rf_importance is not None:
        print("\nTop 5 features:")
        print(rf_importance.head(5))
        results['random_forest']['feature_importance'] = rf_importance

    # XGBoost
    xgb = train_xgboost(X_train_scaled, y_train)
    if xgb is not None:
        print("\n--- XGBoost ---")
        xgb_pred, xgb_report, xgb_cm = evaluate_model(xgb, X_test_scaled, y_test)
        results['xgboost'] = {
            'model': xgb,
            'report': xgb_report,
            'confusion_matrix': xgb_cm,
            'accuracy': xgb_report.get('accuracy', 0)
        }
        print(f"Accuracy: {xgb_report.get('accuracy', 0):.3f}")
        print(classification_report(y_test, xgb_pred, zero_division=0))

    print("\nPrediction analysis complete.")
    return results, feature_cols
