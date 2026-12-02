import os
import pandas as pd
import json
from coingecko_sdk import Coingecko

client = Coingecko(
    demo_api_key=os.getenv('COINGECKO_API_KEY'),
    environment="demo",
)

# This file uses a CoinGecko's SDK, using the demo/keyless API 
# For more information about the endpoints, visit https://docs.coingecko.com/demo/reference/endpoint-overview

# ========================== Macro & Structural Features ======================== #

def get_market_chart_info(currency: str, vs_currency: str):
  '''Return the market data of a cryptocurrency compared to a traditional currency of the past 2 weeks, with an hourly interval.
  Return in JSON format, with 'prices', 'market_caps', and 'total_volumes' as keys. The values are an array of unix timestamp-value pairs.'''

  assert currency == "bitcoin" or currency == "ethereum" or currency == "solana", "Cryptocurrency must be BTC, ETH or SOL!"
  assert vs_currency == "hkd" or vs_currency == "usd", "vs_currency must be either HKD or USD!"
  try:
    #  Use this data to construct:
    #  • Logarithmic returns matrices
    #  • Exponentially Weighted Moving Averages (EWMA) for volatility forecasting
    #  • Rolling asset-to-asset correlations (e.g., SOL/ETH relative beta divergence)
    market_chart_data = client.coins.market_chart.get(
      currency,
      vs_currency=vs_currency,
      interval="hourly",
      days="14",
    )
    return market_chart_data
  except Exception as e:
    print(e)

def get_coin_market_data(vs_currency: str) -> list:
  '''Return market info for Bitcoin, Ethereum and Solana. Returns a list. 
  For more details, visit https://docs.coingecko.com/reference/coins-markets.'''

  assert vs_currency == "hkd" or vs_currency == "usd", "vs_currency must be either HKD or USD!"
  try:
    market_data  = client.coins.markets.get(
      symbols = ['btc', 'eth', 'sol'],
      vs_currency="usd",
    )
    market_data_dicts = [data.model_dump() for data in market_data]
    return market_data_dicts
  except Exception as e:
    print(e)

def get_global_market_info() -> dict:
  '''Return the global market data of all cryptocurrencies. 
  Return in Python dict, with "market_cap_percentage", "market_cap_change_percentage_24h_usd", 
  "volume_change_percentage_24h_usd", "fear_and_greed_index" as keys.'''

  try:
    global_market_data = client.global_.get().model_dump_json(indent=2)
    global_market_data = json.loads(global_market_data)
    global_market_data = global_market_data["data"]
    columns_to_get = [
      "market_cap_percentage",
      "market_cap_change_percentage_24h_usd", 
      "volume_change_percentage_24h_usd", 
      "fear_and_greed_index"
    ]
    return {key: global_market_data[key] for key in columns_to_get if key in global_market_data}
  except Exception as e:
    print(e)

def get_coin_ohlc(currency: str, vs_currency: str):
  '''Return the ohlc data of a cryptocurrency compared to a traditional currency of the last 10 days.
  Return in list format with UNIX timestamp-values (Open, High, Low, Close) pairs.'''

  assert currency == "bitcoin" or currency == "ethereum" or currency == "solana", "Cryptocurrency must be BTC, ETH or SOL!"
  assert vs_currency == "hkd" or vs_currency == "usd", "vs_currency must be either HKD or USD!"
  try:
    crypto_ohlc_data = client.coins.ohlc.get(
      currency,
      vs_currency=vs_currency,
      days=7,
      precision=3
    )
    return crypto_ohlc_data
  except Exception as e:
    print(e)

def get_ohlc_by_pool_address(network: str, pool_address:str = "0x06da0fd433c1a5d7a4faa01111c044910a184553"):
  '''get the OHLCV chart (Open, High, Low, Close, Volume) 
  of a pool based on the provided pool address on a network'''
  
  try: 
    pool_ohlc = client.onchain.networks.pools.ohlcv.get_timeframe(
      "hour",
      network=network,
      pool_address=pool_address,
    )
    return pool_ohlc
  except Exception as e:
    print(e)

# ========================== Onchain Features ======================== #
# TODO: Add Onchain API Wrapper functions. Visit https://docs.coingecko.com/demo/reference/search-pools for reference.