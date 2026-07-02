"""
Merge, feature engineering, and data preparation
"""

import pandas as pd
import numpy as np


def merge_datasets(trader_df, sentiment_df):
    """Merge trader data with sentiment on date with forward fill"""
    df = pd.merge(
        trader_df,
        sentiment_df[['date', 'value', 'classification']],
        on='date',
        how='left'
    )
    df['classification'] = df['classification'].ffill()
    df['value'] = df['value'].ffill()
    return df


def create_features(df):
    """Create derived features used across all analyses"""
    df['is_long'] = df['Direction'].str.contains('Long', na=False)
    df['is_short'] = df['Direction'].str.contains('Short', na=False)
    df['is_open'] = df['Direction'].str.contains('Open', na=False)
    df['is_close'] = df['Direction'].str.contains('Close', na=False)
    df['fee_rate'] = df['Fee'] / df['Size USD'].replace(0, np.nan)
    df['fee_rate'] = df['fee_rate'].fillna(0)
    return df


def classify_sentiment(sent):
    """Map detailed classification to broad Fear/Greed/Neutral"""
    if 'Fear' in str(sent):
        return 'Fear'
    elif 'Greed' in str(sent):
        return 'Greed'
    else:
        return 'Neutral'


def add_sentiment_broad(df):
    """Add broad sentiment column"""
    df['sentiment_broad'] = df['classification'].apply(classify_sentiment)
    return df


def prepare_data(trader_df, sentiment_df):
    """End-to-end data preparation from already-loaded dataframes"""
    df = merge_datasets(trader_df, sentiment_df)
    df = create_features(df)
    df = add_sentiment_broad(df)

    print(f"Data merged: {len(df)} rows")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Unique accounts: {df['Account'].nunique()}")
    print(f"Unique coins: {df['Coin'].nunique()}")

    return df
