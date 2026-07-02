"""
Trader segmentation and archetype identification
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

TARGET_CLUSTERS = 4

FEATURE_COLS = [
    'avg_daily_pnl', 'pnl_std', 'win_rate', 'total_trades',
    'avg_trade_size', 'long_ratio', 'short_ratio',
    'avg_fee_rate', 'crossed_ratio', 'unique_coins'
]


def prepare_trader_features(df):
    """Aggregate to account-level features for clustering"""
    features = df.groupby('Account').agg(
        avg_daily_pnl=('Closed PnL', 'mean'),
        pnl_std=('Closed PnL', 'std'),
        win_rate=('Closed PnL', lambda x: (x > 0).mean()),
        total_trades=('Closed PnL', 'count'),
        avg_trade_size=('Size USD', 'mean'),
        long_ratio=('is_long', 'mean'),
        short_ratio=('is_short', 'mean'),
        avg_fee_rate=('fee_rate', 'mean'),
        crossed_ratio=('Crossed', 'mean'),
        unique_coins=('Coin', 'nunique'),
        total_volume=('Size USD', 'sum')
    ).fillna(0)
    return features


def scale_features(features_df):
    """Standardize features for clustering"""
    scaler = StandardScaler()
    X = features_df[FEATURE_COLS].fillna(0)
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def cluster_traders(X_scaled, n_clusters=TARGET_CLUSTERS):
    """Perform KMeans clustering"""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    return labels, kmeans


def apply_pca(X_scaled, n_components=2):
    """Reduce dimensions for visualization"""
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca


def label_clusters(features_df):
    """Assign human-readable archetype labels to clusters"""
    cluster_profiles = features_df.groupby('cluster')[FEATURE_COLS].mean().round(2)
    labels = {}
    for i in range(len(cluster_profiles)):
        profile = cluster_profiles.loc[i]
        if profile['win_rate'] > 0.5 and profile['avg_daily_pnl'] > 0:
            if profile['long_ratio'] > 0.5:
                labels[i] = 'Bullish Winner'
            else:
                labels[i] = 'Bearish Winner'
        elif profile['win_rate'] < 0.4:
            labels[i] = 'Loser'
        else:
            labels[i] = 'Inconsistent'
    features_df['archetype'] = features_df['cluster'].map(labels)
    return features_df, labels, cluster_profiles


def run_clustering(df):
    """End-to-end trader clustering pipeline"""
    features = prepare_trader_features(df)
    print(f"Trader features: {len(features)} accounts")

    X_scaled, scaler = scale_features(features)
    labels, kmeans = cluster_traders(X_scaled)
    features['cluster'] = labels

    X_pca, pca = apply_pca(X_scaled)
    features['pca1'] = X_pca[:, 0]
    features['pca2'] = X_pca[:, 1]

    features, archetype_labels, profiles = label_clusters(features)

    print("Archetype distribution:")
    print(features['archetype'].value_counts())

    return features, pca, kmeans, scaler
