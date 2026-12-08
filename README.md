# MSBD5017 Crypto Research Agent

This integrated build combines the latest Quant tools with the LangGraph-based
agent workflow. Its default target is the **next five-minute return** for BTC,
ETH or SOL.

## What changed

- Binance five-minute OHLCV bars are the default market input.
- `horizon=1` means the return of the next five-minute bar.
- The price-only and price-plus-on-chain models use identical chronological,
  purged walk-forward folds.
- The enhanced model is allowed to drive the final signal only when it improves
  both error and directional accuracy with statistical support. Otherwise the
  agent automatically uses the price-only baseline.
- Public data are cached; Binance history is requested in 500-bar pages and
  throttled/transient requests are retried with exponential backoff.
- The agent produces research signals and reviewable backtest output. It does
  **not** place trades.
- Every run creates a local SHA-256 audit record. EVM testnet submission remains
  explicit and opt-in.

The detailed architecture, setup and command examples are in
[`README_AGENT.md`](README_AGENT.md). The concise response to the teaching
assistant is in [`TA_RESPONSE.md`](TA_RESPONSE.md).

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 -m agent.runner bitcoin
```

Offline CSV:

```bash
python3 -m agent.runner bitcoin --offline \
  --market-csv data/raw/binance/bitcoin_5m.csv
```

Run all tests:

```bash
python3 -m pytest -q
```

## Interpretation of results

Do not describe the enhanced model as more accurate merely because on-chain
columns are present. Report the chronological out-of-sample comparison and the
decision gate in the generated research record. A rejected gate means that the
current data do not establish additional predictive value beyond price.

## If you want to test the smart contract, check out the README in the hardhat folder.