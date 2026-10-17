import os
import pandas as pd
import json
from coingecko_sdk import Coingecko

client = Coingecko(
    demo_api_key=os.getenv('COINGECKO_API_KEY'),
    environment="demo",
)

def get_market_chart_info(currency: str, vs_currency: str):
  '''Return the market data of a cryptocurrency compared to a traditional currency of the last 10 days, with an hourly interval.
  Return in JSON format, with 'prices', 'market_caps', and 'total_volumes' as keys. The values are an array of unix timestamp-value pairs.'''

  assert currency == "bitcoin" or currency == "ethereum" or currency == "solana", "Cryptocurrency must be BTC, ETH or SOL!"
  assert vs_currency == "hkd" or vs_currency == "usd", "vs_currency must be either HKD or USD!"
  try:
    crypto_market_data = client.coins.market_chart.get(
      currency,
      vs_currency=vs_currency,
      interval="hourly",
      days="10",
    )
    return crypto_market_data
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

# ohlc_chart = get_ohlc_by_pool_address("eth")
# print(ohlc_chart)