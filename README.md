# Trader Performance vs Market Sentiment Analysis

## Overview
This project analyzes the relationship between Bitcoin market sentiment (Fear/Greed Index) and trader performance on the Hyperliquid exchange using 211,224 trades from 32 unique traders across 246 cryptocurrencies.

## Directory Structure
```
├── input/
│   ├── fear_greed_index.csv       # Bitcoin Fear/Greed Index data (2,644 rows)
│   └── historical_trader_data.csv # Hyperliquid trading data (211,224 rows)
├── outputs/                       # Saved charts and CSVs
├── src/
│   ├── load_data.py               # CSV data loading
│   ├── preprocess.py              # Merge, feature engineering
│   ├── analysis.py                # Sentiment performance metrics, t-tests
│   ├── behavioral.py              # Long/short bias, trade frequency, coin preferences
│   ├── clustering.py              # KMeans trader segmentation, PCA
│   ├── predict.py                 # Random Forest + XGBoost next-day PnL prediction
│   ├── strategies.py              # Position sizing, bias adjustment, quality filters, coin selection
│   ├── visualize.py               # Charting + output saving
│   └── dashboard.py               # Streamlit dashboard (6 pages)
├── data_analysis.ipynb            # Jupyter notebook
├── main.py                        # Entry point that runs the full pipeline
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Installation
1. Clone/download this repository
2. Create and activate a virtual environment:
   ```bash
   uv venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```

## Usage

### Run the Full Analysis Pipeline
```bash
source .venv/bin/activate
python main.py
```
This runs all phases: load → preprocess → analysis → behavioral → clustering → predict → strategies → save outputs to `outputs/`.

### Launch the Interactive Dashboard
```bash
source .venv/bin/activate
streamlit run src/dashboard.py
```
Explore 6 pages:
- **Overview** — key metrics, sentiment distribution, PnL distributions
- **Sentiment Performance** — PnL, win rate, trading behavior by sentiment
- **Behavioral Patterns** — long/short bias, trade types, fee analysis
- **Trader Archetypes** — KMeans clustering, PCA visualization
- **Coin Analysis** — top coins by PnL, performance heatmap by sentiment
- **Strategies** — position sizing, bias adjustment, quality filters, coin selection

### Explore with Jupyter Notebook
```bash
source .venv/bin/activate
jupyter notebook data_analysis.ipynb
```
Use the "Trader Env" kernel (registered via `ipykernel`).

## Outputs Generated:
1. **Fear/Greed Index**:
   <img width="1507" height="591" alt="sentiment_timeline" src="https://github.com/user-attachments/assets/83df17b2-f7b3-40e2-a6f0-62c7cd39107e" />
   
2. **Trader Cluster & Archetype**:
   <img width="2384" height="884" alt="trader_clusters" src="https://github.com/user-attachments/assets/77cb60f3-324a-4fca-abb0-dc15a7c49736" />

3. **Coin Performance Heatmap**:
   <img width="1665" height="1184" alt="coin_performance_heatmap" src="https://github.com/user-attachments/assets/2637880e-2504-4fb8-8f77-36999aef06b2" />

## Key Analyses Performed
1. **Sentiment Performance**: How PnL, win rates, and trading volume vary by market sentiment (Fear, Neutral, Greed, Extreme Greed)
2. **Behavioral Patterns**: Changes in long/short bias, trade frequency, position sizing based on sentiment
3. **Trader Archetypes**: KMeans clustering of 32 traders into behavioral profiles ("Loser", "Inconsistent")
4. **Coin Analysis**: Which cryptocurrencies perform best under different sentiment conditions
5. **Predictive Modeling**: Random Forest + XGBoost to predict next-day PnL direction (Down/Flat/Up)
6. **Strategy Recommendations**: Data-driven position sizing, long/short bias, execution quality filters, and coin selection per sentiment regime
7. **Statistical Significance**: T-tests to validate performance differences between sentiment regimes

## Live Dashboard
1. **Sentiment Analysis**:
   <img width="1920" height="1080" alt="Screenshot From 2026-07-02 21-23-15" src="https://github.com/user-attachments/assets/11bbb4dd-a006-4270-a929-df94fdaa368f" />
   
2. **Trader Archetype Strategies**:
   <img width="1920" height="1080" alt="Screenshot From 2026-07-02 21-24-29" src="https://github.com/user-attachments/assets/49d561c8-cb7c-4230-99f8-9b251edb899c" />


## Data Description
- **Fear/Greed Index**: Daily sentiment scores (0-100) with classifications: Extreme Fear, Fear, Neutral, Greed, Extreme Greed
- **Trading Data**: Each row represents a trade with fields including:
  - Trader ID (anonymized), cryptocurrency traded
  - Entry/exit prices, position size, trade direction (Long/Short, Open/Close)
  - Profit/Loss (PnL), timestamps, fees, crossed indicator

## Expected Insights
The analysis aims to answer:
- Do traders perform better in Fear or Greed market conditions?
- How do trading behaviors (position sizing, bias, frequency) change with sentiment?
- Can we identify trader archetypes that consistently perform well across market conditions?
- Can we predict next-day PnL direction from sentiment and past performance?
- What strategies (position sizing, bias, coin selection) work best in each sentiment regime?

## Notes
- The analysis requires approximately 2-5 minutes depending on system performance
- All visualizations are interactive when using the dashboard or Jupyter notebooks
- Results are saved to the `outputs/` directory when running `main.py`
- Python 3.14, matplotlib 3.11+, xgboost 3.3+, streamlit 1.58+
