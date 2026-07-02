"""
Evidence-based strategy recommendations
"""

import pandas as pd
import numpy as np


def sentiment_position_sizing(df):
    """Recommend position size adjustments based on sentiment"""
    sizing = df.groupby('sentiment_broad').agg(
        avg_trade_size=('Size USD', 'mean'),
        median_trade_size=('Size USD', 'median'),
        avg_pnl_per_trade=('Closed PnL', 'mean'),
        win_rate=('Closed PnL', lambda x: (x > 0).mean()),
        trade_volume=('Size USD', 'sum')
    ).round(2)

    sizing['pnl_per_dollar'] = (sizing['avg_pnl_per_trade'] / sizing['avg_trade_size'].replace(0, np.nan)).round(6)
    sizing['recommendation'] = ''
    for idx in sizing.index:
        avg_pnl = sizing.loc[idx, 'avg_pnl_per_trade']
        if avg_pnl > 0:
            sizing.at[idx, 'recommendation'] = 'Aggressive (above-avg size)'
        elif avg_pnl > -0.5:
            sizing.at[idx, 'recommendation'] = 'Moderate (avg size)'
        else:
            sizing.at[idx, 'recommendation'] = 'Conservative (below-avg size or sit out)'
    return sizing


def long_short_bias_adjustment(df):
    """Recommend long/short bias based on sentiment"""
    long_df = df[df['is_long']].groupby('sentiment_broad')['Closed PnL']
    short_df = df[df['is_short']].groupby('sentiment_broad')['Closed PnL']

    bias = pd.DataFrame(index=df['sentiment_broad'].unique())
    bias['long_pnl'] = long_df.mean()
    bias['short_pnl'] = short_df.mean()
    bias['long_win_rate'] = long_df.apply(lambda x: (x > 0).mean())
    bias['short_win_rate'] = short_df.apply(lambda x: (x > 0).mean())
    bias['long_count'] = long_df.count()
    bias['short_count'] = short_df.count()
    bias = bias.round(4).fillna(0)

    bias['recommended_bias'] = ''
    for idx in bias.index:
        if bias.loc[idx, 'long_pnl'] > bias.loc[idx, 'short_pnl']:
            bias.at[idx, 'recommended_bias'] = 'Prefer LONG'
        elif bias.loc[idx, 'short_pnl'] > bias.loc[idx, 'long_pnl']:
            bias.at[idx, 'recommended_bias'] = 'Prefer SHORT'
        else:
            bias.at[idx, 'recommended_bias'] = 'Neutral'
    return bias


def quality_filters(df):
    """Analyze execution quality — crossed trades and fee optimization"""
    quality = df.groupby('sentiment_broad').agg(
        crossed_pct=('Crossed', 'mean'),
        avg_fee_rate=('fee_rate', 'mean'),
        total_fees=('Fee', 'sum'),
    ).round(4)

    crossed_pnl = df[df['Crossed'].astype(bool)].groupby('sentiment_broad')['Closed PnL'].mean()
    not_crossed_pnl = df[~df['Crossed'].astype(bool)].groupby('sentiment_broad')['Closed PnL'].mean()

    quality['crossed_pnl'] = crossed_pnl
    quality['not_crossed_pnl'] = not_crossed_pnl
    quality['crossed_penalty'] = quality['not_crossed_pnl'] - quality['crossed_pnl']

    quality['crossed_pnl'] = quality['crossed_pnl'].fillna(0)
    quality['not_crossed_pnl'] = quality['not_crossed_pnl'].fillna(0)
    quality['crossed_penalty'] = quality['crossed_penalty'].fillna(0)

    quality['recommendation'] = ''
    for idx in quality.index:
        if quality.loc[idx, 'crossed_penalty'] > 0:
            quality.at[idx, 'recommendation'] = 'Avoid crossed trades (worse PnL)'
        else:
            quality.at[idx, 'recommendation'] = 'Crossed trades acceptable'
    return quality


def coin_selection_strategies(df, top_n=10):
    """Best and worst coins to trade in each sentiment"""
    coin_perf = df.groupby(['Coin', 'sentiment_broad']).agg(
        avg_pnl=('Closed PnL', 'mean'),
        win_rate=('Closed PnL', lambda x: (x > 0).mean()),
        trade_count=('Closed PnL', 'count'),
        total_pnl=('Closed PnL', 'sum')
    ).reset_index()

    coin_perf = coin_perf[coin_perf['trade_count'] >= 5].copy()

    strategies = {}
    for sentiment in ['Fear', 'Greed', 'Neutral']:
        subset = coin_perf[coin_perf['sentiment_broad'] == sentiment]
        if len(subset) == 0:
            continue
        best = subset.nlargest(min(top_n, len(subset)), 'avg_pnl')
        worst = subset.nsmallest(min(top_n, len(subset)), 'avg_pnl')
        strategies[sentiment] = {
            'best_coins': best[['Coin', 'avg_pnl', 'win_rate', 'trade_count']].to_dict('records'),
            'worst_coins': worst[['Coin', 'avg_pnl', 'win_rate', 'trade_count']].to_dict('records')
        }
    return strategies


def generate_strategy_report(df, daily, behavioral, trader_features):
    """Generate consolidated strategy recommendations"""
    print("\n" + "=" * 60)
    print("STRATEGY RECOMMENDATIONS")
    print("=" * 60)

    sizing = sentiment_position_sizing(df)
    bias_adj = long_short_bias_adjustment(df)
    quality = quality_filters(df)
    coin_strat = coin_selection_strategies(df)

    print("\n--- POSITION SIZING ---")
    print(sizing[['avg_trade_size', 'avg_pnl_per_trade', 'recommendation']])

    print("\n--- LONG/SHORT BIAS ADJUSTMENT ---")
    print(bias_adj[['recommended_bias']])

    print("\n--- EXECUTION QUALITY ---")
    if 'crossed_penalty' in quality.columns:
        print(quality[['crossed_pct', 'crossed_penalty', 'recommendation']])
    else:
        print(quality[['crossed_pct', 'recommendation']])

    print("\n--- COIN SELECTION ---")
    for sentiment, data in coin_strat.items():
        print(f"\n  {sentiment} — Best coins:")
        for c in data['best_coins'][:3]:
            print(f"    {c['Coin']}: avg PnL ${c['avg_pnl']:.2f}, win rate {c['win_rate']:.1%}")
        print(f"  {sentiment} — Worst coins:")
        for c in data['worst_coins'][:3]:
            print(f"    {c['Coin']}: avg PnL ${c['avg_pnl']:.2f}, win rate {c['win_rate']:.1%}")

    print("\nStrategy analysis complete.")
    return {
        'position_sizing': sizing,
        'bias_adjustment': bias_adj,
        'quality_filters': quality,
        'coin_strategies': coin_strat
    }
