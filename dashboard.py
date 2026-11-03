import streamlit as st
import pandas as pd
import altair as alt
import plotly.graph_objects as go
import math
from data_collection import get_coin_ohlc
from preprocessing import smooth_data, get_market_chart_df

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
    market_chart_df = get_market_chart_df(selected_crypto, vs_currency)
    for col in ['prices', 'market_caps']:
        market_chart_df[f"smoothed_{col}"] = smooth_data(market_chart_df[col])
    ohlc_data = get_coin_ohlc(selected_crypto, vs_currency)

# Process and display charts if market chart info is available
if not market_chart_df.empty:

    # Organize charts into tabs
    tab_price, tab_mcap, tab_vol, tab_ohlc = st.tabs(["Prices", "Market Cap", "Volume", "OHLC"])

    with tab_price:
        st.subheader(f"{selected_crypto_label} Price Chart (Last 10 Days - Hourly)")
        upper_bound, lower_bound = get_chart_upper_lower_bounds(market_chart_df['prices'])

        df_reset = market_chart_df.reset_index()
        # Melt the dataframe into long format
        df_prices_long = df_reset.melt(
            id_vars=['timestamp'],
            value_vars=["prices", "smoothed_prices"],
            var_name="series",
            value_name="Price_Value",
        )

        price_chart = (
            alt.Chart(df_prices_long)
            .mark_line()
            .encode(
                x=alt.X("timestamp:T", title="Timestamp"),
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
        upper_bound, lower_bound = get_chart_upper_lower_bounds(market_chart_df['market_caps'])

        df_reset = market_chart_df.reset_index()
        df_mcap_long = df_reset.melt(
                    id_vars=['timestamp'],
                    value_vars=["market_caps", "smoothed_market_caps"],
                    var_name="series",
                    value_name="Market_Cap",
                )
        
        mcap_chart = (
            alt.Chart(df_mcap_long)
            .mark_line()
            .encode(
                x=alt.X("timestamp:T", title="Timestamp"),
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
        st.bar_chart(market_chart_df[['total_volumes']])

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