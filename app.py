import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StockSense · Market Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:         #0a0d14;
    --bg2:        #111520;
    --bg3:        #181d2e;
    --border:     #1e2540;
    --accent:     #00e5a0;
    --accent2:    #0066ff;
    --warn:       #ff6b35;
    --txt:        #e8eaf0;
    --muted:      #6b7280;
    --up:         #00e5a0;
    --down:       #ff4d6d;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--txt);
}

.stApp { background: var(--bg); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--txt) !important; }

/* Headers */
h1, h2, h3 { font-family: 'DM Serif Display', serif !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px !important;
}
[data-testid="stMetricValue"] { font-family: 'DM Mono', monospace; font-size: 1.6rem !important; }

/* Inputs */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stDateInput > div > div > input {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    color: var(--txt) !important;
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #00b37a) !important;
    color: #000 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    letter-spacing: 0.03em;
    transition: all 0.2s;
}
.stButton > button:hover { opacity: 0.85; transform: translateY(-1px); }

/* DataFrames */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}

/* Dividers */
hr { border-color: var(--border) !important; }

/* Section labels */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
}

/* Prediction box */
.pred-box {
    background: linear-gradient(135deg, #0a1a2e, #0d2040);
    border: 1px solid var(--accent2);
    border-radius: 14px;
    padding: 24px 28px;
    text-align: center;
}
.pred-box .pred-price {
    font-family: 'DM Mono', monospace;
    font-size: 2.6rem;
    font-weight: 500;
    color: var(--accent);
}
.pred-box .pred-label {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 4px;
}

/* Info banner */
.info-banner {
    background: var(--bg3);
    border-left: 3px solid var(--accent2);
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    font-size: 0.85rem;
    color: var(--muted);
    margin: 12px 0;
}

/* Popular tickers chip row */
.chip {
    display: inline-block;
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 4px 12px;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    margin: 3px;
    color: var(--muted);
}
</style>
""", unsafe_allow_html=True)

# ─── Helpers ────────────────────────────────────────────────────────────────
POPULAR = {
    "🇺🇸 US": ["AAPL", "TSLA", "MSFT", "GOOGL", "AMZN", "NVDA", "META"],
    "🇮🇳 India": ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "WIPRO.NS"],
    "🌐 ETFs": ["SPY", "QQQ", "NIFTY50.NS"],
}

@st.cache_data(ttl=300, show_spinner=False)
def fetch_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        return pd.DataFrame()
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    return df

@st.cache_data(ttl=300, show_spinner=False)
def fetch_info(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info
        return info
    except Exception:
        return {}

def compute_mas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["MA50"]  = df["Close"].rolling(50).mean()
    df["MA100"] = df["Close"].rolling(100).mean()
    return df

def run_lr_prediction(df: pd.DataFrame):
    close = df["Close"].dropna().values.reshape(-1, 1)
    if len(close) < 30:
        return None, None, None, None
    X = np.arange(len(close)).reshape(-1, 1)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = close[:split], close[split:]
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    next_day = model.predict([[len(close)]])[0][0]
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    return next_day, mae, r2, (X_test.flatten(), y_test.flatten(), y_pred.flatten())

def plotly_theme() -> dict:
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#e8eaf0"),
        xaxis=dict(gridcolor="#1e2540", linecolor="#1e2540", showgrid=True),
        yaxis=dict(gridcolor="#1e2540", linecolor="#1e2540", showgrid=True),
        margin=dict(l=0, r=0, t=30, b=0),
    )

# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 StockSense")
    st.markdown("<div class='section-label'>Ticker Symbol</div>", unsafe_allow_html=True)
    ticker = st.text_input("", value="AAPL", placeholder="e.g. AAPL, TSLA, TCS.NS").upper().strip()

    st.markdown("<br><div class='section-label'>Popular Tickers</div>", unsafe_allow_html=True)
    for region, tickers in POPULAR.items():
        st.markdown(f"**{region}**")
        chips_html = "".join(f"<span class='chip'>{t}</span>" for t in tickers)
        st.markdown(chips_html, unsafe_allow_html=True)

    st.markdown("<br><div class='section-label'>Date Range</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("From", value=datetime.today() - timedelta(days=365*2))
    with col2:
        end_date   = st.date_input("To",   value=datetime.today())

    analyze = st.button("⚡ Analyze", use_container_width=True)

    st.markdown("---")
    st.markdown("<div class='section-label'>Display Options</div>", unsafe_allow_html=True)
    show_volume  = st.checkbox("Show Volume Chart",  value=True)
    show_ma      = st.checkbox("Show Moving Averages", value=True)
    show_candle  = st.checkbox("Candlestick Mode",   value=False)
    show_table   = st.checkbox("Show Data Table",    value=True)

    st.markdown("---")
    st.caption("Data powered by Yahoo Finance · ML via scikit-learn")

# ─── Main ───────────────────────────────────────────────────────────────────
st.markdown("<h1 style='margin-bottom:0'>Stock Market Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b7280;margin-top:4px'>Company stock analysis & next-day price prediction</p>", unsafe_allow_html=True)
st.markdown("---")

if not analyze and "df" not in st.session_state:
    # Landing state
    st.markdown("""
    <div class='info-banner'>
        👈 Enter a <strong>stock ticker</strong> in the sidebar, pick a date range, and hit <strong>Analyze</strong> to get started.
        <br>Examples: <code>AAPL</code> (Apple), <code>TSLA</code> (Tesla), <code>TCS.NS</code> (TCS India), <code>RELIANCE.NS</code> (Reliance)
    </div>
    """, unsafe_allow_html=True)

    # Demo cards
    cols = st.columns(4)
    demos = [("AAPL","Apple Inc.","🍎"), ("TSLA","Tesla Inc.","⚡"),
             ("TCS.NS","Tata Consultancy","🔵"), ("RELIANCE.NS","Reliance Ind.","🔴")]
    for col, (sym, name, icon) in zip(cols, demos):
        with col:
            st.metric(label=f"{icon} {name}", value=sym, delta="Click to analyze")
    st.stop()

# ─── Fetch Data ─────────────────────────────────────────────────────────────
with st.spinner(f"Fetching data for **{ticker}**…"):
    df = fetch_data(ticker, str(start_date), str(end_date))
    info = fetch_info(ticker)

if df.empty:
    st.error(f"❌ No data found for **{ticker}**. Check the ticker symbol and date range.")
    st.stop()

st.session_state["df"] = df
df = compute_mas(df)

# ─── Company Header ─────────────────────────────────────────────────────────
company_name = info.get("longName", ticker)
sector       = info.get("sector", "—")
industry     = info.get("industry", "—")
currency     = info.get("currency", "USD")
exchange     = info.get("exchange", "—")

st.markdown(f"<h2 style='margin-bottom:2px'>{company_name} <span style='color:#6b7280;font-size:1rem'>({ticker})</span></h2>", unsafe_allow_html=True)
st.markdown(f"<span style='color:#6b7280;font-size:0.85rem'>{sector} · {industry} · {exchange}</span>", unsafe_allow_html=True)
st.markdown("")

# ─── Key Metrics Row ────────────────────────────────────────────────────────
latest    = df["Close"].iloc[-1]
prev      = df["Close"].iloc[-2] if len(df) > 1 else latest
chg       = latest - prev
chg_pct   = (chg / prev) * 100
period_hi = df["Close"].max()
period_lo = df["Close"].min()
avg_vol   = df["Volume"].mean()
total_days = len(df)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Last Close",    f"{currency} {latest:,.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
c2.metric("Period High",   f"{currency} {period_hi:,.2f}")
c3.metric("Period Low",    f"{currency} {period_lo:,.2f}")
c4.metric("Avg Volume",    f"{avg_vol:,.0f}")
c5.metric("Trading Days",  f"{total_days}")

st.markdown("---")

# ─── Price Chart ────────────────────────────────────────────────────────────
st.markdown("<div class='section-label'>Price History</div>", unsafe_allow_html=True)

if show_volume:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.04,
    )
else:
    fig = make_subplots(rows=1, cols=1)

# Candlestick or Line
if show_candle:
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="OHLC",
        increasing_line_color="#00e5a0", decreasing_line_color="#ff4d6d",
    ), row=1, col=1)
else:
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"],
        name="Close",
        line=dict(color="#00e5a0", width=2),
        fill="tozeroy",
        fillcolor="rgba(0,229,160,0.06)",
    ), row=1, col=1)

# Moving averages
if show_ma:
    if df["MA50"].notna().any():
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MA50"],
            name="MA 50", line=dict(color="#0066ff", width=1.5, dash="dot"),
        ), row=1, col=1)
    if df["MA100"].notna().any():
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MA100"],
            name="MA 100", line=dict(color="#ff6b35", width=1.5, dash="dash"),
        ), row=1, col=1)

# Volume
if show_volume:
    colors = ["#00e5a0" if c >= o else "#ff4d6d"
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"],
        name="Volume", marker_color=colors, opacity=0.7,
    ), row=2, col=1)

fig.update_layout(
    **plotly_theme(),
    height=520,
    hovermode="x unified",
    xaxis_rangeslider_visible=False,
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2540", orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
)
st.plotly_chart(fig, use_container_width=True)

# ─── Moving Average Analysis ─────────────────────────────────────────────────
if show_ma:
    st.markdown("---")
    st.markdown("<div class='section-label'>Moving Average Analysis</div>", unsafe_allow_html=True)
    st.markdown("<h3>Trend Signals</h3>", unsafe_allow_html=True)

    ma50_last  = df["MA50"].dropna().iloc[-1]  if df["MA50"].notna().any() else None
    ma100_last = df["MA100"].dropna().iloc[-1] if df["MA100"].notna().any() else None

    ta1, ta2, ta3 = st.columns(3)
    with ta1:
        if ma50_last:
            signal = "🟢 Above MA50 (Bullish)" if latest > ma50_last else "🔴 Below MA50 (Bearish)"
            st.metric("50-Day MA", f"{ma50_last:,.2f}", signal)
    with ta2:
        if ma100_last:
            signal = "🟢 Above MA100 (Bullish)" if latest > ma100_last else "🔴 Below MA100 (Bearish)"
            st.metric("100-Day MA", f"{ma100_last:,.2f}", signal)
    with ta3:
        if ma50_last and ma100_last:
            cross = "🟢 Golden Cross" if ma50_last > ma100_last else "🔴 Death Cross"
            st.metric("MA Cross Signal", cross, f"MA50 {'>' if ma50_last > ma100_last else '<'} MA100")

    # Standalone MA chart
    fig_ma = go.Figure()
    fig_ma.add_trace(go.Scatter(x=df.index, y=df["Close"],
                                 name="Close", line=dict(color="#e8eaf0", width=1.5)))
    if df["MA50"].notna().any():
        fig_ma.add_trace(go.Scatter(x=df.index, y=df["MA50"],
                                     name="MA 50", line=dict(color="#0066ff", width=2)))
    if df["MA100"].notna().any():
        fig_ma.add_trace(go.Scatter(x=df.index, y=df["MA100"],
                                     name="MA 100", line=dict(color="#ff6b35", width=2)))
    fig_ma.update_layout(**plotly_theme(), height=320,
                          hovermode="x unified",
                          legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2540", orientation="h", yanchor="bottom", y=1.01))
    st.plotly_chart(fig_ma, use_container_width=True)

# ─── ML Prediction ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='section-label'>Machine Learning Prediction</div>", unsafe_allow_html=True)
st.markdown("<h3>Linear Regression · Next-Day Forecast</h3>", unsafe_allow_html=True)

next_price, mae, r2, split_data = run_lr_prediction(df)

if next_price is None:
    st.warning("Not enough data points for prediction (need at least 30 trading days).")
else:
    price_delta   = next_price - latest
    price_delta_p = (price_delta / latest) * 100

    pc1, pc2 = st.columns([1, 2])
    with pc1:
        direction = "📈" if price_delta >= 0 else "📉"
        colour    = "#00e5a0" if price_delta >= 0 else "#ff4d6d"
        st.markdown(f"""
        <div class='pred-box'>
            <div class='pred-label'>Predicted Next-Day Close</div>
            <div class='pred-price' style='color:{colour}'>{direction} {currency} {next_price:,.2f}</div>
            <div class='pred-label' style='margin-top:8px; color:{colour}'>
                {price_delta:+.2f} ({price_delta_p:+.2f}%) vs last close
            </div>
            <hr style='border-color:#1e2540; margin:16px 0'>
            <div style='display:flex; justify-content:space-around; font-family:"DM Mono",monospace; font-size:0.8rem'>
                <div><div style='color:#6b7280'>MAE</div><div>{mae:.4f}</div></div>
                <div><div style='color:#6b7280'>R² Score</div><div>{r2:.4f}</div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='info-banner' style='margin-top:12px'>
            ⚠️ This prediction uses <strong>Linear Regression</strong> on historical closing prices as a basic ML demonstration.
            It is <strong>not</strong> financial advice. Always consult a qualified advisor before making investment decisions.
        </div>
        """, unsafe_allow_html=True)

    with pc2:
        if split_data:
            x_test, y_test, y_pred = split_data
            idx_test = df.index[-len(x_test):]

            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(
                x=df.index, y=df["Close"].values.flatten(),
                name="Historical", line=dict(color="#6b7280", width=1.5)
            ))
            fig_pred.add_trace(go.Scatter(
                x=idx_test, y=y_test,
                name="Actual (test)", line=dict(color="#00e5a0", width=2)
            ))
            fig_pred.add_trace(go.Scatter(
                x=idx_test, y=y_pred,
                name="LR Predicted", line=dict(color="#0066ff", width=2, dash="dot")
            ))
            # Next-day marker
            tomorrow = df.index[-1] + pd.tseries.offsets.BDay(1)
            fig_pred.add_trace(go.Scatter(
                x=[tomorrow], y=[next_price],
                name="Next Day", mode="markers",
                marker=dict(color="#ff6b35", size=12, symbol="star"),
            ))
            fig_pred.update_layout(**plotly_theme(), height=340, hovermode="x unified",
                                    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2540", orientation="h", yanchor="bottom", y=1.01))
            st.plotly_chart(fig_pred, use_container_width=True)

# ─── Returns Distribution ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='section-label'>Returns Analysis</div>", unsafe_allow_html=True)
st.markdown("<h3>Daily Returns Distribution</h3>", unsafe_allow_html=True)

daily_returns = df["Close"].pct_change().dropna() * 100

rc1, rc2 = st.columns([2, 1])
with rc1:
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=daily_returns, nbinsx=60,
        marker_color="#0066ff", opacity=0.75,
        name="Daily Returns %",
    ))
    fig_hist.add_vline(x=daily_returns.mean(), line_color="#00e5a0", line_dash="dash",
                        annotation_text=f" Mean: {daily_returns.mean():.2f}%")
    fig_hist.update_layout(**plotly_theme(), height=280, xaxis_title="Daily Return (%)", yaxis_title="Frequency")
    st.plotly_chart(fig_hist, use_container_width=True)

with rc2:
    st.metric("Avg Daily Return",  f"{daily_returns.mean():.4f}%")
    st.metric("Std Deviation",     f"{daily_returns.std():.4f}%")
    st.metric("Best Day",          f"{daily_returns.max():.2f}%")
    st.metric("Worst Day",         f"{daily_returns.min():.2f}%")
    pos_days = (daily_returns > 0).sum()
    st.metric("Positive Days",     f"{pos_days} / {len(daily_returns)}")

# ─── Data Table ─────────────────────────────────────────────────────────────
if show_table:
    st.markdown("---")
    st.markdown("<div class='section-label'>Historical Data</div>", unsafe_allow_html=True)
    st.markdown("<h3>Stock Data Table</h3>", unsafe_allow_html=True)

    display_cols = [c for c in ["Open","High","Low","Close","Volume"] if c in df.columns]
    display_df   = df[display_cols].copy()
    display_df.index = display_df.index.strftime("%Y-%m-%d")
    display_df   = display_df.sort_index(ascending=False)

    # Round numeric cols
    for col in ["Open","High","Low","Close"]:
        if col in display_df.columns:
            display_df[col] = display_df[col].round(2)

    n_rows = st.slider("Rows to display", 10, min(500, len(display_df)), 50, step=10)
    st.dataframe(display_df.head(n_rows), use_container_width=True, height=380)

    csv = display_df.to_csv().encode("utf-8")
    st.download_button(
        label="⬇️ Download CSV",
        data=csv,
        file_name=f"{ticker}_stock_data.csv",
        mime="text/csv",
    )

# ─── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#6b7280; font-size:0.75rem'>"
    "StockSense · Data via Yahoo Finance · ML via scikit-learn · "
    "Not financial advice · For educational purposes only"
    "</p>",
    unsafe_allow_html=True
)
