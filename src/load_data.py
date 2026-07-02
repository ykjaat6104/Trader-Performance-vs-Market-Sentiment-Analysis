"""
Load and clean both CSV datasets
"""

import pandas as pd
import numpy as np


def load_sentiment_data(path='input/fear_greed_index.csv'):
    """Load Fear/Greed Index CSV"""
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    print(f"Sentiment data: {len(df)} rows")
    return df


def load_trader_data(path='input/historical_trader_data.csv'):
    """Load Hyperliquid trader data CSV with timestamp conversion"""
    df = pd.read_csv(path)

    # Convert timestamps
    df['timestamp_dt'] = pd.to_datetime(df['Timestamp'], unit='ms')
    df['date'] = df['timestamp_dt'].dt.date
    df['date'] = pd.to_datetime(df['date'])

    # Extract time components
    df['hour'] = df['timestamp_dt'].dt.hour
    df['day_of_week'] = df['timestamp_dt'].dt.day_name()
    df['month'] = df['timestamp_dt'].dt.month_name()

    print(f"Trader data: {len(df)} rows")
    print(f"Unique accounts: {df['Account'].nunique()}")
    print(f"Unique coins: {df['Coin'].nunique()}")

    return df
