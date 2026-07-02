"""
Core sentiment vs performance analysis
"""

import pandas as pd
import numpy as np
from scipy import stats


def daily_aggregation(df):
    """Aggregate to daily per-trader metrics"""
    daily = df.groupby(['date', 'Account', 'classification', 'sentiment_broad']).agg(
        daily_pnl=('Closed PnL', 'sum'),
        trade_count=('Closed PnL', 'count'),
        win_count=('Closed PnL', lambda x: (x > 0).sum()),
        avg_size=('Size USD', 'mean'),
        volume=('Size USD', 'sum'),
        long_trades=('is_long', 'sum'),
        short_trades=('is_short', 'sum'),
        value=('value', 'first')
    ).reset_index()

    daily['win_rate'] = daily['win_count'] / daily['trade_count']
    daily['long_ratio'] = daily['long_trades'] / daily['trade_count']
    daily['short_ratio'] = daily['short_trades'] / daily['trade_count']

    return daily


def sentiment_performance_metrics(daily):
    """Compute performance metrics grouped by sentiment classification"""
    perf = daily.groupby('classification').agg(
        avg_daily_pnl=('daily_pnl', 'mean'),
        median_daily_pnl=('daily_pnl', 'median'),
        avg_win_rate=('win_rate', 'mean'),
        avg_trades=('trade_count', 'mean'),
        avg_volume=('volume', 'mean'),
        avg_long_ratio=('long_ratio', 'mean'),
        avg_short_ratio=('short_ratio', 'mean')
    ).round(2)
    return perf


def statistical_tests(daily):
    """Run t-test comparing Fear vs Greed daily PnL"""
    fear_pnl = daily[daily['sentiment_broad'] == 'Fear']['daily_pnl']
    greed_pnl = daily[daily['sentiment_broad'] == 'Greed']['daily_pnl']
    result = None
    if len(fear_pnl) > 0 and len(greed_pnl) > 0:
        t_stat, p_val = stats.ttest_ind(fear_pnl, greed_pnl, equal_var=False)
        result = {
            't_statistic': round(t_stat, 3),
            'p_value': round(p_val, 4),
            'fear_mean_pnl': fear_pnl.mean(),
            'greed_mean_pnl': greed_pnl.mean(),
            'difference': greed_pnl.mean() - fear_pnl.mean()
        }
    return result


def regime_win_rate_stats(daily):
    """Win rate stats by broad sentiment regime"""
    return daily.groupby('sentiment_broad')['win_rate'].agg(['mean', 'std', 'count']).round(3)


def run_analysis(df):
    """Run all sentiment performance analysis"""
    daily = daily_aggregation(df)
    perf = sentiment_performance_metrics(daily)
    ttest = statistical_tests(daily)
    regime = regime_win_rate_stats(daily)
    return daily, perf, ttest, regime
