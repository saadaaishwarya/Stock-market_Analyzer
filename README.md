# 📈 StockSense — Stock Market Analyzer

A sleek Streamlit web app to analyze and predict company stock prices using ML.

## Features
- 🏢 **Stock Selection** — Any ticker: AAPL, TSLA, RELIANCE.NS, TCS.NS, etc.
- 📅 **Custom Date Range** — Pick any historical window
- 📈 **Price Charts** — Line or Candlestick mode
- 📊 **Moving Averages** — 50-day & 100-day with trend signals (Golden/Death Cross)
- 🤖 **ML Prediction** — Linear Regression next-day price forecast with MAE & R² metrics
- 📉 **Returns Analysis** — Daily returns histogram & statistics
- 📋 **Data Table** — Historical OHLCV with CSV export

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`

## Usage
1. Enter a ticker in the sidebar (e.g. `AAPL`, `TCS.NS`)
2. Select date range
3. Toggle display options
4. Click **⚡ Analyze**

## Ticker Examples
| Company           | Ticker        |
|-------------------|---------------|
| Apple             | AAPL          |
| Tesla             | TSLA          |
| Microsoft         | MSFT          |
| Google            | GOOGL         |
| NVIDIA            | NVDA          |
| Reliance Ind.     | RELIANCE.NS   |
| Tata Consultancy  | TCS.NS        |
| Infosys           | INFY.NS       |
| HDFC Bank         | HDFCBANK.NS   |

> ⚠️ **Disclaimer**: For educational purposes only. Not financial advice.
