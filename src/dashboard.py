"""
Streamlit Dashboard for Trader Performance vs Market Sentiment Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(__file__))

from load_data import load_sentiment_data, load_trader_data
from preprocess import prepare_data
from analysis import run_analysis
from behavioral import run_analysis as run_behavioral
from clustering import run_clustering
from strategies import generate_strategy_report

# Page configuration
st.set_page_config(
    page_title="Trader Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("📊 Trader Performance vs Market Sentiment Analysis")
st.markdown("""
**Analyzing how Bitcoin Fear/Greed Index impacts trader performance on Hyperliquid**

This dashboard explores the relationship between market sentiment and trading behavior, 
performance metrics, and trader archetypes.
""")

# Load data
@st.cache_data
def load_data():
    sentiment_df = load_sentiment_data('input/fear_greed_index.csv')
    trader_df = load_trader_data('input/historical_trader_data.csv')
    return prepare_data(trader_df, sentiment_df)

# Main app
def main():
    with st.spinner("Loading data..."):
        df = load_data()
    
    st.sidebar.header("Analysis Options")
    analysis_type = st.sidebar.radio(
        "Select Analysis",
        ["Overview", "Sentiment Performance", "Behavioral Patterns", "Trader Archetypes", "Coin Analysis", "Strategies"]
    )
    
    if analysis_type == "Overview":
        show_overview(df)
    elif analysis_type == "Sentiment Performance":
        show_sentiment_performance(df)
    elif analysis_type == "Behavioral Patterns":
        show_behavioral_patterns(df)
    elif analysis_type == "Trader Archetypes":
        show_trader_archetypes(df)
    elif analysis_type == "Coin Analysis":
        show_coin_analysis(df)
    elif analysis_type == "Strategies":
        show_strategies(df)

def show_overview(df):
    """Display overview metrics"""
    st.header("📈 Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Trades", f"{len(df):,}")
    
    with col2:
        st.metric("Unique Traders", f"{df['Account'].nunique()}")
    
    with col3:
        st.metric("Unique Coins", f"{df['Coin'].nunique()}")
    
    with col4:
        profitable = (df['Closed PnL'] > 0).sum()
        win_rate = (profitable / len(df)) * 100
        st.metric("Overall Win Rate", f"{win_rate:.1f}%")
    
    # Sentiment distribution
    st.subheader("Market Sentiment Distribution")
    sentiment_counts = df['classification'].value_counts()
    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Distribution of Market Sentiment",
        color_discrete_sequence=px.colors.sequential.RdBu
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # PnL distribution by sentiment
    st.subheader("PnL Distribution by Sentiment")
    fig = px.box(
        df, 
        x='classification', 
        y='Closed PnL',
        title="Profit/Loss Distribution by Market Sentiment",
        points="outliers"
    )
    fig.update_layout(xaxis_title="Market Sentiment", yaxis_title="PnL ($)")
    st.plotly_chart(fig, use_container_width=True)

def show_sentiment_performance(df):
    """Display sentiment performance analysis"""
    st.header("📊 Sentiment Performance Analysis")
    
    # Daily aggregation
    daily = df.groupby(['date', 'Account', 'classification', 'sentiment_broad']).agg(
        daily_pnl=('Closed PnL', 'sum'),
        trade_count=('Closed PnL', 'count'),
        win_count=('Closed PnL', lambda x: (x > 0).sum()),
        avg_size=('Size USD', 'mean'),
        volume=('Size USD', 'sum'),
        long_trades=('is_long', 'sum'),
        short_trades=('is_short', 'sum')
    ).reset_index()
    
    daily['win_rate'] = daily['win_count'] / daily['trade_count']
    daily['long_ratio'] = daily['long_trades'] / daily['trade_count']
    daily['short_ratio'] = daily['short_trades'] / daily['trade_count']
    
    # Performance by sentiment
    sentiment_perf = daily.groupby('classification').agg(
        avg_daily_pnl=('daily_pnl', 'mean'),
        median_daily_pnl=('daily_pnl', 'median'),
        avg_win_rate=('win_rate', 'mean'),
        avg_trades=('trade_count', 'mean'),
        avg_volume=('volume', 'mean'),
        avg_long_ratio=('long_ratio', 'mean'),
        avg_short_ratio=('short_ratio', 'mean')
    ).round(2)
    
    # Display performance metrics
    st.subheader("Performance Metrics by Sentiment")
    st.dataframe(sentiment_perf.style.background_gradient(cmap='RdYlGn', subset=['avg_daily_pnl', 'avg_win_rate']))
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            sentiment_perf.reset_index(),
            x='classification',
            y='avg_daily_pnl',
            title="Average Daily PnL by Sentiment",
            color='avg_daily_pnl',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="Market Sentiment", yaxis_title="Average Daily PnL ($)")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(
            sentiment_perf.reset_index(),
            x='classification',
            y='avg_win_rate',
            title="Average Win Rate by Sentiment",
            color='avg_win_rate',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_title="Market Sentiment", yaxis_title="Win Rate")
        st.plotly_chart(fig, use_container_width=True)
    
    # Trading behavior
    st.subheader("Trading Behavior by Sentiment")
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            sentiment_perf.reset_index(),
            x='classification',
            y='avg_trades',
            title="Average Trades per Day by Sentiment",
            color='avg_trades',
            color_continuous_scale='Blues'
        )
        fig.update_layout(xaxis_title="Market Sentiment", yaxis_title="Trades per Day")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Long Ratio',
            x=sentiment_perf.index,
            y=sentiment_perf['avg_long_ratio'],
            marker_color='blue'
        ))
        fig.add_trace(go.Bar(
            name='Short Ratio',
            x=sentiment_perf.index,
            y=sentiment_perf['avg_short_ratio'],
            marker_color='red'
        ))
        fig.update_layout(
            title="Long/Short Ratio by Sentiment",
            xaxis_title="Market Sentiment",
            yaxis_title="Ratio",
            barmode='stack'
        )
        st.plotly_chart(fig, use_container_width=True)

def show_behavioral_patterns(df):
    """Display behavioral patterns analysis"""
    st.header("🔍 Behavioral Patterns Analysis")
    
    # Behavioral metrics by sentiment
    behavioral = df.groupby('sentiment_broad').agg(
        total_trades=('Closed PnL', 'count'),
        win_pct=('Closed PnL', lambda x: (x > 0).mean()),
        avg_pnl=('Closed PnL', 'mean'),
        median_pnl=('Closed PnL', 'median'),
        long_pct=('is_long', 'mean'),
        short_pct=('is_short', 'mean'),
        open_pct=('is_open', 'mean'),
        close_pct=('is_close', 'mean'),
        avg_size=('Size USD', 'mean'),
        avg_fee_rate=('fee_rate', 'mean'),
        crossed_pct=('Crossed', 'mean')
    ).round(4)
    for col in ['win_pct', 'long_pct', 'short_pct', 'open_pct', 'close_pct', 'avg_fee_rate', 'crossed_pct']:
        behavioral[col] *= 100
    behavioral = behavioral.round(2)
    
    st.subheader("Behavioral Metrics by Sentiment")
    st.dataframe(behavioral.style.background_gradient(cmap='Blues', subset=['win_pct', 'avg_pnl']))
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            behavioral.reset_index(),
            x='sentiment_broad',
            y='win_pct',
            title="Win Rate by Sentiment (%)",
            color='win_pct',
            color_continuous_scale='Greens'
        )
        fig.update_layout(xaxis_title="Market Sentiment", yaxis_title="Win Rate (%)")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(
            behavioral.reset_index(),
            x='sentiment_broad',
            y='avg_pnl',
            title="Average PnL per Trade by Sentiment ($)",
            color='avg_pnl',
            color_continuous_scale='RdBu'
        )
        fig.update_layout(xaxis_title="Market Sentiment", yaxis_title="Average PnL ($)")
        st.plotly_chart(fig, use_container_width=True)
    
    # Long/Short bias
    st.subheader("Long/Short Bias by Sentiment")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Long %',
        x=behavioral.index,
        y=behavioral['long_pct'],
        marker_color='blue'
    ))
    fig.add_trace(go.Bar(
        name='Short %',
        x=behavioral.index,
        y=behavioral['short_pct'],
        marker_color='red'
    ))
    fig.update_layout(
        title="Long/Short Bias by Market Sentiment",
        xaxis_title="Market Sentiment",
        yaxis_title="Percentage (%)",
        barmode='group'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Trade type distribution
    st.subheader("Trade Type Distribution by Sentiment")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Open',
        x=behavioral.index,
        y=behavioral['open_pct'],
        marker_color='green'
    ))
    fig.add_trace(go.Bar(
        name='Close',
        x=behavioral.index,
        y=behavioral['close_pct'],
        marker_color='orange'
    ))
    fig.update_layout(
        title="Open vs Close Trades by Sentiment",
        xaxis_title="Market Sentiment",
        yaxis_title="Percentage (%)",
        barmode='group'
    )
    st.plotly_chart(fig, use_container_width=True)

def show_trader_archetypes(df):
    """Display trader archetypes analysis"""
    st.header("👥 Trader Archetypes Analysis")
    
    with st.spinner("Analyzing trader archetypes..."):
        # Prepare trader features
        trader_features = df.groupby('Account').agg(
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
        
        # Perform clustering
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        
        feature_cols = ['avg_daily_pnl', 'pnl_std', 'win_rate', 'total_trades', 
                       'avg_trade_size', 'long_ratio', 'short_ratio', 
                       'avg_fee_rate', 'crossed_ratio', 'unique_coins']
        
        X = trader_features[feature_cols].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        trader_features['cluster'] = kmeans.fit_predict(X_scaled)
        
        # PCA for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        trader_features['pca1'] = X_pca[:, 0]
        trader_features['pca2'] = X_pca[:, 1]
        
        # Label clusters
        cluster_profiles = trader_features.groupby('cluster')[feature_cols].mean().round(2)
        cluster_labels = {}
        for i in range(4):
            profile = cluster_profiles.loc[i]
            if profile['win_rate'] > 0.5 and profile['avg_daily_pnl'] > 0:
                if profile['long_ratio'] > 0.5:
                    cluster_labels[i] = 'Bullish Winner'
                else:
                    cluster_labels[i] = 'Bearish Winner'
            elif profile['win_rate'] < 0.4:
                cluster_labels[i] = 'Loser'
            else:
                cluster_labels[i] = 'Inconsistent'
        
        trader_features['archetype'] = trader_features['cluster'].map(cluster_labels)
    
    # Display archetype distribution
    st.subheader("Trader Archetype Distribution")
    archetype_counts = trader_features['archetype'].value_counts()
    fig = px.pie(
        values=archetype_counts.values,
        names=archetype_counts.index,
        title="Distribution of Trader Archetypes",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Show archetype characteristics
    st.subheader("Archetype Characteristics")
    archetype_stats = trader_features.groupby('archetype')[['avg_daily_pnl', 'win_rate', 'total_trades', 
                                                          'long_ratio', 'short_ratio']].mean().round(2)
    st.dataframe(archetype_stats.style.background_gradient(cmap='RdYlGn', subset=['avg_daily_pnl', 'win_rate']))
    
    # PCA visualization
    st.subheader("PCA Visualization of Trader Clusters")
    fig = px.scatter(
        trader_features,
        x='pca1',
        y='pca2',
        color='archetype',
        title="Trader Clusters in PCA Space",
        hover_data=['avg_daily_pnl', 'win_rate', 'total_trades']
    )
    fig.update_layout(
        xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
        yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Archetype performance
    st.subheader("Performance by Archetype")
    fig = px.box(
        trader_features,
        x='archetype',
        y='avg_daily_pnl',
        title="Average Daily PnL by Trader Archetype",
        points="all"
    )
    fig.update_layout(xaxis_title="Trader Archetype", yaxis_title="Average Daily PnL ($)")
    st.plotly_chart(fig, use_container_width=True)

def show_coin_analysis(df):
    """Display coin analysis"""
    st.header("💰 Coin Analysis")
    
    # Coin performance by sentiment
    coin_sentiment = df.groupby(['Coin', 'classification']).agg(
        total_pnl=('Closed PnL', 'sum'),
        avg_pnl=('Closed PnL', 'mean'),
        trade_count=('Closed PnL', 'count'),
        win_rate=('Closed PnL', lambda x: (x > 0).mean()),
        avg_size=('Size USD', 'mean'),
        long_ratio=('is_long', 'mean'),
        short_ratio=('is_short', 'mean')
    ).reset_index()
    
    # Filter for coins with sufficient data
    coin_stats = coin_sentiment[coin_sentiment['trade_count'] >= 10].copy()
    
    st.subheader("Top 10 Coins by Total PnL")
    top_coins = df.groupby('Coin')['Closed PnL'].sum().sort_values(ascending=False).head(10)
    fig = px.bar(
        x=top_coins.values,
        y=top_coins.index,
        orientation='h',
        title="Top 10 Coins by Total Profit/Loss",
        labels={'x': 'Total PnL ($)', 'y': 'Coin'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Coin performance heatmap
    st.subheader("Coin Performance by Sentiment (Average PnL)")
    # Pivot for heatmap
    pivot_data = coin_stats.pivot(index='Coin', columns='classification', values='avg_pnl')
    # Fill NaN with 0 for better visualization
    pivot_data = pivot_data.fillna(0)
    
    # Select top 20 coins by absolute PnL for clarity
    top_20_coins = df.groupby('Coin')['Closed PnL'].sum().abs().sort_values(ascending=False).head(20).index
    plot_data = pivot_data.loc[top_20_coins]
    
    fig = px.imshow(
        plot_data.values,
        labels=dict(x="Market Sentiment", y="Coin", color="Avg PnL ($)"),
        x=plot_data.columns,
        y=plot_data.index,
        color_continuous_scale="RdBu",
        aspect="auto"
    )
    fig.update_layout(title="Average PnL per Coin by Sentiment (Top 20 by Volume)")
    st.plotly_chart(fig, use_container_width=True)
    
    # Most traded coins
    st.subheader("Most Traded Coins")
    most_traded = df['Coin'].value_counts().head(10)
    fig = px.bar(
        x=most_traded.values,
        y=most_traded.index,
        orientation='h',
        title="Top 10 Most Traded Coins",
        labels={'x': 'Number of Trades', 'y': 'Coin'}
    )
    st.plotly_chart(fig, use_container_width=True)

def show_strategies(df):
    """Display strategy recommendations"""
    st.header("🎯 Strategy Recommendations")
    
    with st.spinner("Generating strategy recommendations..."):
        daily, perf, ttest, regime = run_analysis(df)
        bias, freq, coins, hourly = run_behavioral(df)
        trader_features, pca, kmeans, scaler = run_clustering(df)
        strategies = generate_strategy_report(df, daily, bias, trader_features)
    
    # Position sizing
    st.subheader("📏 Position Sizing by Sentiment")
    sizing = strategies['position_sizing'][['avg_trade_size', 'avg_pnl_per_trade', 'recommendation']]
    st.dataframe(sizing.style.background_gradient(cmap='RdYlGn', subset=['avg_pnl_per_trade']))
    
    # Bias adjustment
    st.subheader("🔄 Long/Short Bias Adjustment")
    bias_adj = strategies['bias_adjustment'][['long_pnl', 'short_pnl', 'recommended_bias']]
    st.dataframe(bias_adj.style.background_gradient(cmap='RdYlGn', subset=['long_pnl', 'short_pnl']))
    
    # Quality filters
    st.subheader("✅ Execution Quality Filters")
    quality = strategies['quality_filters']
    if 'crossed_penalty' in quality.columns:
        st.dataframe(quality[['crossed_pct', 'crossed_penalty', 'recommendation']].style.background_gradient(cmap='RdYlGn_r', subset=['crossed_pct']))
    else:
        st.dataframe(quality[['crossed_pct', 'recommendation']])
    
    # Coin selection
    st.subheader("💰 Coin Selection Strategies")
    coin_strat = strategies['coin_strategies']
    tab_names = list(coin_strat.keys())
    if tab_names:
        tabs = st.tabs(tab_names)
        for tab, sentiment in zip(tabs, tab_names):
            with tab:
                col1, col2 = st.columns(2)
                data = coin_strat[sentiment]
                with col1:
                    st.markdown("**Best Coins**")
                    best_df = pd.DataFrame(data['best_coins']).head(5)
                    st.dataframe(best_df.style.background_gradient(cmap='Greens', subset=['avg_pnl']))
                with col2:
                    st.markdown("**Worst Coins**")
                    worst_df = pd.DataFrame(data['worst_coins']).head(5)
                    st.dataframe(worst_df.style.background_gradient(cmap='Reds_r', subset=['avg_pnl']))


if __name__ == "__main__":
    main()
