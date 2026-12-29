import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from openai import OpenAI

from forecaster_fixed import get_or_train_model, make_forecast

st.set_page_config(page_title="Forecast Desktop", page_icon="📈", layout="wide")

# Sidebar styling
st.markdown("""
<style>
    section[data-testid="stSidebar"] { background-color: #1e3a5f !important; }
    section[data-testid="stSidebar"] * { color: white !important; }
    details summary {
        background-color: #2a6f97 !important; color: white !important;
        border-radius: 6px !important; padding: 8px 12px !important; font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

st.title("Global Economy Indicators – Forecast Dashboard")

# Sidebar
with st.sidebar:
    st.header("Forecast Settings")
    historical_days = st.slider("Historical periods on chart", 30, 365, 60)
    corr_min = st.slider("Min correlation", 0.0, 0.5, 0.10, 0.05)
    corr_max = st.slider("Max correlation", 0.10, 0.80, 0.35, 0.05)
    retrain = st.button("Retrain models", type="primary")

# Tickers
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

# Horizontal radio
selected = st.radio(
    "Select indicator",
    list(TICKERS.keys()),
    horizontal=True,
    label_visibility="collapsed",
)

@st.cache_data(ttl=3600)
def load_price_data(tickers_dict, period="2y"):
    symbols = list(tickers_dict.values())
    data = yf.download(symbols, period=period, progress=False, auto_adjust=True)["Close"]
    reverse_map = {v: k for k, v in tickers_dict.items()}
    data.columns = [reverse_map.get(c, c) for c in data.columns]
    return data.dropna(how="all")

with st.spinner("Loading market data..."):
    raw_df = load_price_data(TICKERS)

if selected not in raw_df.columns:
    st.error(f"No data for {selected}")
    st.stop()

# Current price + change
last_price = float(raw_df[selected].dropna().iloc[-1])
prev_price = float(raw_df[selected].dropna().iloc[-2]) if len(raw_df[selected].dropna()) > 1 else last_price
change_pct = (last_price - prev_price) / prev_price * 100 if prev_price else 0

col1, col2 = st.columns([1, 3])
with col1:
    st.subheader(selected)
    st.metric(label="Current", value=f"{last_price:,.4f}", delta=f"{change_pct:+.2f}%")

# Forecast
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

        # Historical
        hist = raw_df[selected].dropna().tail(historical_days)
        hist_df = hist.reset_index()
        hist_df.columns = ["Date", "Price"]

        # LLM overlay
        llm_forecast = None
        llm_view = "NEUTRAL"
        llm_comment = ""
        try:
            api_key = st.secrets.get("XAI_API_KEY")
            if api_key:
                client = OpenAI(api_key=api_key, base_url="https://api.x.ai/v1")
                prompt = (
                    f"Give a short fundamental view (BULLISH/BEARISH/NEUTRAL) and a 10-day price adjustment factor "
                    f"(e.g. 1.02 for +2%) for {selected}. Reply only with JSON: "
                    '{"view":"BEARISH","factor":0.98,"comment":"short reason"}'
                )
                resp = client.chat.completions.create(
                    model="grok-2-latest",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=150,
                )
                content = resp.choices[0].message.content.strip()
                data = json.loads(content)
                llm_view = data.get("view", "NEUTRAL")
                factor = float(data.get("factor", 1.0))
                llm_comment = data.get("comment", "")
                llm_forecast = forecast_df.copy()
                llm_forecast["Forecast"] = llm_forecast["Forecast"] * factor
            else:
                st.warning("No XAI_API_KEY in secrets")
        except Exception as e:
            st.warning(f"LLM overlay failed: {e}")

        # Plot
        fig = go.Figure()

        # Historical
        fig.add_trace(go.Scatter(
            x=hist_df["Date"], y=hist_df["Price"],
            mode="lines", name="Close", line=dict(color="#1f77b4", width=2)
        ))

        # LSTM forecast (red)
        fig.add_trace(go.Scatter(
            x=forecast_df["Date"], y=forecast_df["Forecast"],
            mode="lines+markers", name="LSTM Forecast (technical)",
            line=dict(color="#ff4b4b", dash="dash", width=2),
            marker=dict(size=6)
        ))

        # LLM forecast (yellow diamonds)
        if llm_forecast is not None:
            fig.add_trace(go.Scatter(
                x=llm_forecast["Date"], y=llm_forecast["Forecast"],
                mode="lines+markers", name="LLM Forecast (fundamental)",
                line=dict(color="#ffd700", width=2),
                marker=dict(size=8, symbol="diamond", color="#ffd700")
            ))

        # Vertical dashed "Today" line
        today = raw_df.index[-1]
        fig.add_vline(
            x=today,
            line_dash="dash",
            line_color="gray",
            annotation_text="Today",
            annotation_position="top right",
        )

        fig.update_layout(
            title=f"{selected} ({TICKERS[selected]})",
            xaxis_title="Date",
            yaxis_title="Price",
            height=500,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=40, t=60, b=40),
        )

        with col2:
            st.plotly_chart(fig, use_container_width=True)

        # LLM view box
        with col1:
            if llm_view != "NEUTRAL" or llm_comment:
                color = "red" if "BEAR" in llm_view.upper() else "green" if "BULL" in llm_view.upper() else "gray"
                st.markdown(f"**LLM view: <span style='color:{color}'>{llm_view}</span>**", unsafe_allow_html=True)
                if llm_comment:
                    st.write(llm_comment)

    except Exception as e:
        st.error(f"Forecast error: {e}")
