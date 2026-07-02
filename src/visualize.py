"""
All charting functions with output saving
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

OUTPUT_DIR = 'outputs'


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_figure(fig, filename, dpi=150):
    """Save figure to outputs/ directory"""
    _ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    print(f"Saved: {path}")
    return path


def save_dataframe(df, filename):
    """Save dataframe as CSV to outputs/"""
    _ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=True)
    print(f"Saved: {path}")
    return path


def plot_sentiment_timeline(sentiment_df, ax=None, save=True):
    """Fear/Greed index value over time"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))
    daily = sentiment_df.set_index('date')['value'].sort_index()
    ax.plot(daily.index, daily.values, color='purple', alpha=0.7)
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
    ax.fill_between(daily.index, 0, 50, alpha=0.1, color='red')
    ax.fill_between(daily.index, 50, 100, alpha=0.1, color='green')
    ax.set_title('Fear/Greed Index Over Time', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Index Value')
    ax.set_ylim(0, 100)
    fig = ax.figure
    if save:
        save_figure(fig, 'sentiment_timeline.png')
    return fig


def plot_pnl_by_sentiment(daily, ax=None, save=True):
    """Box plot of daily PnL by sentiment classification"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    sentiment_order = ['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed']
    available = [s for s in sentiment_order if s in daily['classification'].values]
    if len(available) > 1:
        data = [daily[daily['classification'] == s]['daily_pnl'].values for s in available]
        bp = ax.boxplot(data, patch_artist=True)
        ax.set_xticklabels(available)
        colors = ['#ff6b6b', '#ffa726', '#66bb6a', '#43a047']
        for patch, color in zip(bp['boxes'], colors[:len(available)]):
            patch.set_facecolor(color)
    ax.set_title('Daily PnL Distribution by Sentiment', fontsize=14, fontweight='bold')
    ax.set_ylabel('Daily PnL ($)')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    fig = ax.figure
    if save:
        save_figure(fig, 'pnl_by_sentiment.png')
    return fig


def plot_win_rate_by_sentiment(sentiment_perf, ax=None, save=True):
    """Bar chart of win rate by sentiment"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        sentiment_perf.index,
        sentiment_perf['avg_win_rate'],
        color=['#ff6b6b', '#ffa726', '#66bb6a', '#43a047'][:len(sentiment_perf)]
    )
    ax.set_title('Average Win Rate by Sentiment', fontsize=14, fontweight='bold')
    ax.set_ylabel('Win Rate')
    ax.tick_params(axis='x', rotation=45)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.1%}', ha='center', va='bottom')
    fig = ax.figure
    if save:
        save_figure(fig, 'win_rate_by_sentiment.png')
    return fig


def plot_long_short_bias(bias, ax=None, save=True):
    """Long vs short ratio by sentiment"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    bias[['long_pct', 'short_pct']].plot(kind='bar', ax=ax, color=['#2196f3', '#ff5722'])
    ax.set_title('Long vs Short Bias by Sentiment', fontsize=14, fontweight='bold')
    ax.set_ylabel('Proportion of Trades')
    ax.tick_params(axis='x', rotation=45)
    ax.legend()
    fig = ax.figure
    if save:
        save_figure(fig, 'long_short_bias.png')
    return fig


def plot_trade_volume_by_sentiment(df, ax=None, save=True):
    """Trade volume by sentiment"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    volume = df.groupby('classification')['Size USD'].sum() / 1e6
    bars = ax.bar(
        volume.index,
        volume.values,
        color=['#ff6b6b', '#ffa726', '#66bb6a', '#43a047'][:len(volume)]
    )
    ax.set_title('Total Trade Volume by Sentiment', fontsize=14, fontweight='bold')
    ax.set_ylabel('Volume (Millions USD)')
    ax.tick_params(axis='x', rotation=45)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.1f}M', ha='center', va='bottom')
    fig = ax.figure
    if save:
        save_figure(fig, 'trade_volume_by_sentiment.png')
    return fig


def plot_trader_clusters(trader_features, save=True):
    """PCA scatter of trader clusters + key metrics bar chart"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    cluster_colors = {0: '#2196f3', 1: '#ff5722', 2: '#4caf50', 3: '#ffc107'}
    for cluster_id in sorted(trader_features['cluster'].unique()):
        subset = trader_features[trader_features['cluster'] == cluster_id]
        axes[0].scatter(
            subset['pca1'], subset['pca2'],
            c=cluster_colors[cluster_id], label=f'Cluster {cluster_id}',
            s=100, alpha=0.7, edgecolors='black', linewidth=0.5
        )
    axes[0].set_title('Trader Clusters (PCA Projection)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('First Principal Component')
    axes[0].set_ylabel('Second Principal Component')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    archetype_stats = trader_features.groupby('archetype')[['avg_daily_pnl', 'win_rate', 'total_trades']].mean()
    x = range(len(archetype_stats))
    width = 0.25
    for i, col in enumerate(['avg_daily_pnl', 'win_rate', 'total_trades']):
        axes[1].bar([xi + i * width for xi in x], archetype_stats[col], width,
                    label=col.replace('_', ' ').title())
    axes[1].set_title('Key Metrics by Trader Archetype', fontsize=14, fontweight='bold')
    axes[1].set_xticks([xi + width for xi in x])
    axes[1].set_xticklabels(archetype_stats.index, rotation=45)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        save_figure(fig, 'trader_clusters.png')
    return fig


def plot_coin_performance_heatmap(df, top_n=20, save=True):
    """Heatmap of average PnL per coin by sentiment"""
    coin_sentiment = df.groupby(['Coin', 'classification']).agg(
        avg_pnl=('Closed PnL', 'mean'),
        trade_count=('Closed PnL', 'count')
    ).reset_index()

    pivot = coin_sentiment.pivot(index='Coin', columns='classification', values='avg_pnl').fillna(0)
    top_coins = df.groupby('Coin')['Closed PnL'].sum().abs().sort_values(ascending=False).head(top_n).index
    plot_data = pivot.loc[top_coins]

    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.4)))
    sns.heatmap(plot_data, cmap='RdBu', center=0, annot=True, fmt='.0f', ax=ax)
    ax.set_title(f'Avg PnL per Coin by Sentiment (Top {top_n})', fontsize=14, fontweight='bold')
    ax.set_ylabel('Coin')
    ax.set_xlabel('Market Sentiment')
    plt.tight_layout()
    if save:
        save_figure(fig, 'coin_performance_heatmap.png')
    return fig


def save_all_outputs(df, daily, sentiment_perf, bias, trader_features):
    """Save all dataframes and key figures to outputs/"""
    save_dataframe(daily, 'daily_aggregation.csv')
    save_dataframe(sentiment_perf, 'sentiment_performance.csv')
    save_dataframe(bias, 'behavioral_patterns.csv')
    save_dataframe(trader_features, 'trader_features.csv')
    if 'sentiment_broad' in daily.columns:
        save_dataframe(
            daily.groupby('sentiment_broad')['win_rate'].agg(['mean', 'std', 'count']).round(3),
            'win_rate_by_sentiment.csv'
        )
    print(f"\nAll outputs saved to '{OUTPUT_DIR}/'")
