import streamlit as st
import pandas as pd
import altair as alt
import plotly.graph_objects as go
import math
from data_collection import get_market_chart_info, get_coin_ohlc
from preprocessing import smooth_data

def get_chart_upper_lower_bounds(df_values) -> tuple:
    upper_bound = math.ceil(df_values.max()/1000) * 1000
    lower_bound = math.trunc(df_values.min()/1000) * 1000
    if upper_bound - lower_bound <= 1000:
        return df_values.max(), df_values.min()
    return upper_bound, lower_bound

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
    df_prices['Smoothed'] = smooth_data(df_prices["Price"])

    df_market_caps = pd.DataFrame(market_caps, columns=["Timestamp", "Market Cap"])
    df_market_caps["Timestamp"] = pd.to_datetime(df_market_caps["Timestamp"], unit="ms")
    df_market_caps['Smoothed'] = smooth_data(df_market_caps["Market Cap"])

    df_volumes = pd.DataFrame(total_volumes, columns=["Timestamp", "Volume"])
    df_volumes["Timestamp"] = pd.to_datetime(df_volumes["Timestamp"], unit="ms")
    df_volumes.set_index("Timestamp", inplace=True)

    # Organize charts into tabs
    tab_price, tab_mcap, tab_vol, tab_ohlc = st.tabs(["Prices", "Market Cap", "Volume", "OHLC"])

    with tab_price:
        st.subheader(f"{selected_crypto_label} Price Chart (Last 10 Days - Hourly)")
        upper_bound, lower_bound = get_chart_upper_lower_bounds(df_prices['Price'])

        # Melt the dataframe into long format
        df_prices_long = df_prices.melt(
            id_vars=["Timestamp"],
            value_vars=["Price", "Smoothed"],
            var_name="series",
            value_name="Price_Value",
        )

        price_chart = (
            alt.Chart(df_prices_long)
            .mark_line()
            .encode(
                x=alt.X("Timestamp:T", title="Timestamp"),
                y=alt.Y(
                    "Price_Value:Q",
                    scale=alt.Scale(domain=[
                        lower_bound, 
                        upper_bound
                        ]),  # Min Y set to 50, Max Y set to 70
                ),
                color=alt.Color("series:N")
            )
        )
        st.altair_chart(price_chart, theme="streamlit")

    with tab_mcap:
        st.subheader(f"{selected_crypto_label} Market Capitalization Chart (Last 10 Days)")
        upper_bound, lower_bound = get_chart_upper_lower_bounds(df_market_caps['Market Cap'])

        df_mcap_long = df_market_caps.melt(
                    id_vars=["Timestamp"],
                    value_vars=["Market Cap", "Smoothed"],
                    var_name="series",
                    value_name="Market_Cap",
                )
        
        mcap_chart = (
            alt.Chart(df_mcap_long)
            .mark_line()
            .encode(
                x=alt.X("Timestamp:T", title="Timestamp"),
                y=alt.Y(
                    "Market_Cap:Q",
                    scale=alt.Scale(domain=[
                        lower_bound, 
                        upper_bound
                        ]),
                ),
                color=alt.Color("series:N")
            )
        )
        st.altair_chart(mcap_chart, theme="streamlit")

    with tab_vol:
        st.subheader(f"{selected_crypto_label} Trading Volume Chart (Last 10 Days)")
        st.bar_chart(df_volumes)

    with tab_ohlc:
        st.subheader(f"{selected_crypto_label} OHLC Chart (Last 7 Days)")
        if ohlc_data:
            df_ohlc = pd.DataFrame(ohlc_data, columns=["Timestamp", "Open", "High", "Low", "Close"])
            df_ohlc["Timestamp"] = pd.to_datetime(df_ohlc["Timestamp"], unit="ms")
            df_ohlc.set_index("Timestamp", inplace=True)
            fig = go.Figure(data=go.Candlestick(x=df_ohlc.index,
                                                open=df_ohlc['Open'],
                                                high=df_ohlc['High'],
                                                low=df_ohlc['Low'],
                                                close=df_ohlc['Close']))
            st.plotly_chart(fig)
        else:
            st.warning("Could not retrieve OHLC data for the selected asset.")
else:
    st.error("Failed to retrieve market chart data from CoinGecko. Please ensure your `COINGECKO_API_KEY` environment variable is set.")