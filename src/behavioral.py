"""
Behavioral patterns analysis
"""

import pandas as pd
import numpy as np


def behavioral_patterns(df):
    """Long/short bias, trade types, fees, and execution quality by sentiment"""
    bias = df.groupby('sentiment_broad').agg(
        long_pct=('is_long', 'mean'),
        short_pct=('is_short', 'mean'),
        open_pct=('is_open', 'mean'),
        close_pct=('is_close', 'mean'),
        avg_fee_rate=('fee_rate', 'mean'),
        crossed_pct=('Crossed', 'mean'),
        avg_size=('Size USD', 'mean'),
        trade_count=('Closed PnL', 'count')
    ).round(3)
    return bias


def trading_frequency(df):
    """Trading frequency metrics by sentiment"""
    freq = df.groupby('sentiment_broad').agg(
        trades_per_account=('Account', 'count'),
        unique_accounts=('Account', 'nunique'),
        avg_trades_per_account=('Account', lambda x: len(x) / x.nunique())
    ).round(0).astype(int)
    return freq


def coin_preferences(df, top_n=5):
    """Top coins traded in each sentiment regime"""
    prefs = {}
    for sentiment in ['Fear', 'Greed', 'Neutral']:
        subset = df[df['sentiment_broad'] == sentiment]
        if len(subset) > 0:
            prefs[sentiment] = subset['Coin'].value_counts().head(top_n).to_dict()
        else:
            prefs[sentiment] = {}
    return prefs


def time_patterns(df):
    """Hourly trading activity by sentiment"""
    hourly = df.groupby(['hour', 'sentiment_broad']).size().unstack(fill_value=0)
    return hourly


def run_analysis(df):
    """Run all behavioral analysis"""
    bias = behavioral_patterns(df)
    freq = trading_frequency(df)
    coins = coin_preferences(df)
    hourly = time_patterns(df)
    return bias, freq, coins, hourly
