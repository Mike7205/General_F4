import json
from datetime import date, datetime, timedelta
from pathlib import Path

from openai import OpenAI
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from forecaster_fixed import get_or_train_model, make_forecast

st.set_page_config(page_title="Forecast Desktop", page_icon="📈", layout="wide")

# Sidebar – dark background + white text
st.markdown("""
<style>
    section[data-testid="stSidebar"] { background-color: #1e3a5f !important; }
    section[data-testid="stSidebar"] * { color: white !important; }
    details summary {
        background-color: #2a6f97 !important; 
        color: white !important;
        border-radius: 6px !important; 
        padding: 8px 12px !important; 
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

st.title("Global Economy Indicators – Forecast Dashboard")

st.info("LSTM + Attention model | Features auto-selected by Pearson correlation | 10 business days forecast | LLM fundamental overlay")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Forecast Settings")
    historical_days = st.slider("Historical periods on chart", min_value=30, max_value=365, value=60)
    corr_min = st.slider("Min correlation", 0.0, 0.5, 0.10, 0.05)
    corr_max = st.slider("Max correlation", 0.10, 0.80, 0.35, 0.05)
    retrain = st.button("Retrain models", type="primary")

# ---------- Tickers ----------
TICKERS = {
    "SP_500": "^GSPC",
    "Hang Seng": "^HSI",
    "Brent Crude": "BZ=F",
    "Gold": "GC=F",
    "Nikkei 225": "^N225",
    "DAX": "^GDAXI",
    "EUR_USD": "EURUSD=X",
    "USD_JPY": "JPY=X",
    "US Dollar Index": "DX-Y.NYB",
    "10Y Bond": "^TNX",
}

selected = st.selectbox("Select indicator", list(TICKERS.keys()))

# ---------- Data loading ----------
@st.cache_data(ttl=3600)
def load_price_data(tickers_dict, period="2y"):
    symbols = list(tickers_dict.values())
    data = yf.download(symbols, period=period, progress=False, auto_adjust=True)["Close"]
    # Rename columns to friendly names
    reverse_map = {v: k for k, v in tickers_dict.items()}
    data.columns = [reverse_map.get(c, c) for c in data.columns]
    return data.dropna(how="all")

with st.spinner("Loading market data..."):
    raw_df = load_price_data(TICKERS)

if selected not in raw_df.columns:
    st.error(f"No data for {selected}")
    st.stop()

# ---------- Forecast ----------
with st.spinner(f"Preparing forecast for {selected}..."):
    try:
        model, scaler, features = get_or_train_model(
            target=selected,
            raw_df=raw_df,
            retrain=retrain,
            corr_min=corr_min,
            corr_max=corr_max,
        )
        forecast_df = make_forecast(selected, raw_df, model, scaler, features)

        # Historical data for chart
        hist = raw_df[selected].dropna().tail(historical_days)
        hist_df = hist.reset_index()
        hist_df.columns = ["Date", "Price"]

        # Combine for plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_df["Date"], y=hist_df["Price"],
            mode="lines", name="Historical", line=dict(color="#1f77b4")
        ))
        fig.add_trace(go.Scatter(
            x=forecast_df["Date"], y=forecast_df["Forecast"],
            mode="lines+markers", name="Forecast",
            line=dict(color="#ff4b4b", dash="dash"),
            marker=dict(size=6)
        ))
        fig.update_layout(
            title=f"{selected} – 10-day Forecast",
            xaxis_title="Date",
            yaxis_title="Price",
            height=500,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Current value
        last_price = raw_df[selected].iloc[-1]
        st.metric(label=selected, value=f"{last_price:,.4f}")

    except Exception as e:
        st.error(f"Forecast error: {e}")

# ---------- Optional LLM section (placeholder) ----------
with st.expander("LLM Fundamental Overlay (optional)"):
    st.write("Here you can later add the Grok/xAI fundamental commentary using the API key from Secrets.")
