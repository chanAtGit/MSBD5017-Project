import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from data_collection import get_market_chart_info, get_coin_ohlc

def get_market_chart_df(selected_crypto, vs_currency = 'hkd') -> pd.DataFrame:
    '''Create pandas dataframe with market chart data'''
    market_chart_data = get_market_chart_info(selected_crypto, vs_currency)
    # Create individual DataFrames and set the timestamp as the index automatically
    prices_df = pd.DataFrame(market_chart_data.prices, columns=['timestamp', 'prices']).set_index('timestamp')
    caps_df = pd.DataFrame(market_chart_data.market_caps, columns=['timestamp', 'market_caps']).set_index('timestamp')
    vols_df = pd.DataFrame(market_chart_data.total_volumes, columns=['timestamp', 'total_volumes']).set_index('timestamp')
    
    # Combine using a proper index join (handles missing/mismatched intervals safely)
    df = prices_df.join([caps_df, vols_df], how='outer')
    
    # Convert the index to datetime
    df.index = pd.to_datetime(df.index, unit='ms')
    return df

def smooth_data(data, window_length=12, polyorder=2):
    """Smooth the data using Savitzky-Golay filter."""
    if len(data) < window_length:
        raise ValueError("Data length must be greater than window length.")
    return savgol_filter(data, window_length=window_length, polyorder=polyorder)

# TODO: Construct Pipeline here
def get_dataframe_with_pipeline(selected_crypto):
    pass
   # 1. Raw Prices → 2. Log Returns →  3. SavGol Filter (Denoising) → 4. EWMA (Volatility/Trend)

    # Step 1 TODO: Get raw data
    df = get_market_chart_df(selected_crypto)

    # Step 2 TODO: Get prediction target -> 5 day forward return
    df = df.sort_index(axis=0)
    # Data has hourly interval and covers the past 10 days.
    df['5_day_forward_return'] = (df['prices'].shift(-5*24) / df['prices']) - 1
    # P.S. the bottom 120 rows will have NaN values for 5_day_forward_returns

    # Step 4 TODO: Get Log Returns (Also prediction target)
    df['5_day_log_return'] = np.log(df['prices'].shift(-5*24) / df['prices'])

    # Step 3 TODO: Apply Savgol-Golay Filter
    df['prices'] = smooth_data(df['prices'])
    df['market_caps'] = smooth_data(df['market_caps'])

    # Step 5: TODO: Get EWMA
    # 1. Trend: EWMA on smoothed prices (e.g., 24-hour span for hourly data)
    df['ewma_trend_24h'] = df['prices'].ewm(span=24, adjust=False).mean()
    # 2. Volatility: EWMA standard deviation on log returns to capture risk
    df['ewma_volatility_24h'] = df['5_day_log_return'].ewm(span=24, adjust=False).std()

    # Step 6: To be continued...
    return df

# print(get_dataframe_with_pipeline('ethereum').shape)