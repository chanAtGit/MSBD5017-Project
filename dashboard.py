import streamlit as st
import pandas as pd
from data_collection import get_market_chart_info, get_coin_ohlc

st.title("Blockchain-Native AI Research Agent for On-Chain Crypto Quantitative Analysis")
st.write("Public market data is collected from CoinGecko.")

# Sidebar controls for user inputs
st.sidebar.header("Dashboard Configuration")

crypto_options = {
    "Bitcoin (BTC)": "bitcoin",
    "Ethereum (ETH)": "ethereum",
    "Solana (SOL)": "solana"
}
selected_crypto_label = st.sidebar.selectbox("Select Cryptocurrency", list(crypto_options.keys()))
selected_crypto = crypto_options[selected_crypto_label]

vs_currency = st.sidebar.selectbox("Select Currency", ["usd", "hkd"]).lower()

st.header(f"Market Analysis: {selected_crypto_label} ({vs_currency.upper()})")

# Fetch data using wrapper functions from data_collection.py
with st.spinner("Fetching data from CoinGecko..."):
    market_chart_data = get_market_chart_info(selected_crypto, vs_currency)
    ohlc_data = get_coin_ohlc(selected_crypto, vs_currency)

# Process and display charts if market chart info is available
if market_chart_data:
    prices = market_chart_data.prices
    market_caps = market_chart_data.market_caps
    total_volumes = market_chart_data.total_volumes

    # Convert timestamps and construct DataFrames with Datetime index
    df_prices = pd.DataFrame(prices, columns=["Timestamp", "Price"])
    df_prices["Timestamp"] = pd.to_datetime(df_prices["Timestamp"], unit="ms")
    df_prices.set_index("Timestamp", inplace=True)

    df_market_caps = pd.DataFrame(market_caps, columns=["Timestamp", "Market Cap"])
    df_market_caps["Timestamp"] = pd.to_datetime(df_market_caps["Timestamp"], unit="ms")
    df_market_caps.set_index("Timestamp", inplace=True)

    df_volumes = pd.DataFrame(total_volumes, columns=["Timestamp", "Volume"])
    df_volumes["Timestamp"] = pd.to_datetime(df_volumes["Timestamp"], unit="ms")
    df_volumes.set_index("Timestamp", inplace=True)

    # Organize charts into tabs
    tab_price, tab_mcap, tab_vol, tab_ohlc = st.tabs(["Prices", "Market Cap", "Volume", "OHLC"])

    with tab_price:
        st.subheader(f"{selected_crypto_label} Price Chart (Last 10 Days - Hourly)")
        st.line_chart(df_prices)

    with tab_mcap:
        st.subheader(f"{selected_crypto_label} Market Capitalization Chart (Last 10 Days)")
        st.line_chart(df_market_caps)

    with tab_vol:
        st.subheader(f"{selected_crypto_label} Trading Volume Chart (Last 10 Days)")
        st.bar_chart(df_volumes)

    with tab_ohlc:
        st.subheader(f"{selected_crypto_label} OHLC Chart (Last 7 Days)")
        if ohlc_data:
            df_ohlc = pd.DataFrame(ohlc_data, columns=["Timestamp", "Open", "High", "Low", "Close"])
            df_ohlc["Timestamp"] = pd.to_datetime(df_ohlc["Timestamp"], unit="ms")
            df_ohlc.set_index("Timestamp", inplace=True)
            st.line_chart(df_ohlc)
        else:
            st.warning("Could not retrieve OHLC data for the selected asset.")
else:
    st.error("Failed to retrieve market chart data from CoinGecko. Please ensure your `COINGECKO_API_KEY` environment variable is set.")