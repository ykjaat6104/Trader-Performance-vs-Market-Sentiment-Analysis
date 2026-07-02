"""
Trader Performance vs Market Sentiment Analysis
Entry point — orchestrates all modules end-to-end
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from load_data import load_sentiment_data, load_trader_data
from preprocess import prepare_data
from analysis import run_analysis
from behavioral import run_analysis as run_behavioral
from clustering import run_clustering
from predict import run_prediction
from strategies import generate_strategy_report
from visualize import save_all_outputs


def main():
    print("=" * 60)
    print("TRADER PERFORMANCE vs MARKET SENTIMENT ANALYSIS")
    print("=" * 60)

    print("\n--- Loading & Preparing Data ---")
    sentiment_df = load_sentiment_data('input/fear_greed_index.csv')
    trader_df = load_trader_data('input/historical_trader_data.csv')
    df = prepare_data(trader_df, sentiment_df)

    print("\n--- Sentiment Performance Analysis ---")
    daily, sentiment_perf, ttest, regime = run_analysis(df)
    print("Performance by sentiment classification:")
    print(sentiment_perf)
    if ttest:
        print(f"\nFear vs Greed t-test: t={ttest['t_statistic']}, p={ttest['p_value']}")

    print("\n--- Behavioral Patterns ---")
    bias, freq, coins, hourly = run_behavioral(df)
    print("Behavioral patterns by sentiment:")
    print(bias)

    print("\n--- Trader Clustering ---")
    trader_features, pca, kmeans, scaler = run_clustering(df)

    print("\n--- Predictive Model ---")
    prediction_results, feature_cols = run_prediction(daily)

    print("\n--- Strategy Recommendations ---")
    strategies = generate_strategy_report(df, daily, bias, trader_features)

    print("\n--- Saving Outputs ---")
    save_all_outputs(df, daily, sentiment_perf, bias, trader_features)

    if 'random_forest' in prediction_results:
        rf_importance = prediction_results['random_forest'].get('feature_importance')
        if rf_importance is not None:
            rf_importance.to_csv('outputs/feature_importance.csv', index=False)
            print("Saved: outputs/feature_importance.csv")

    print("\n" + "=" * 60)
    print("FULL ANALYSIS COMPLETE")
    print("=" * 60)
    print("All outputs saved to outputs/")
    print("=" * 60)

    return {
        'df': df,
        'daily': daily,
        'sentiment_perf': sentiment_perf,
        'ttest': ttest,
        'bias': bias,
        'trader_features': trader_features,
        'prediction_results': prediction_results,
        'strategies': strategies
    }


if __name__ == "__main__":
    results = main()
