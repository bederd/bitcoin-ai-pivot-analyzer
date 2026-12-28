# Bitcoin AI Pivot Analyzer

Industrial Engineering graduation thesis project (ESOGÜ). Machine learning pipeline and Streamlit interface estimating the breakout or reversal probability of dynamic support and resistance pivot levels in BTC/USD price data.

## Features

- **Pivot Classification:** Trains Gradient Boosting (`XGBoost`, `GradientBoostingClassifier`) and `RandomForest` models on historical OHLCV data.
- **Technical Features:** Computes RSI, MACD, ATR, Bollinger Bands, and VWAP via `ta`.
- **Market Sentiment:** Incorporates Fear & Greed Index signals into the feature pipeline.
- **Streamlit Dashboard:** Interactive UI (`app.py`) for model training, ticker selection, and plotting predicted support/resistance levels with reversal probabilities.

## Tech Stack

- Python 3.8+, Pandas, NumPy, Matplotlib
- Scikit-learn, XGBoost, `ta`
- Streamlit

## Running Locally

```bash
git clone https://github.com/bederd/bitcoin-ai-pivot-analyzer.git
cd bitcoin-ai-pivot-analyzer
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`, select an asset in the sidebar, train the model, and run pivot analysis.

## Repository Structure

```text
.
├── app.py                   # Streamlit dashboard entry point
├── run_pipeline.py          # End-to-end training and evaluation runner
├── test_financial_tuning.py # Hyperparameter tuning tests
├── src/                     # Data loader, technical features, training, and analysis logic
├── models/                  # Saved model artifacts
├── docs/                    # Graduation thesis report (DOCX) and presentation (PDF)
└── *.ipynb                  # Exploratory thesis notebook
```
