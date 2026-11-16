# AI Agent & Decision Layer — Integration v1

This working copy adds the orchestration layer without modifying teammates' original branches.

## Current workflow

`START -> fetch_data -> validate_data -> run_quant -> interpret -> create_audit -> submit_audit -> END`

Conditional stops occur after fetch, validation, quant research, interpretation, or audit-record creation failures.
A blockchain submission failure is reported separately and does **not** overwrite a successful quantitative research result.

## What is real vs temporary

### Real integration
- `crypto_quant/` is copied from the Quant-tools branch.
- The agent calls `crypto_quant.run_quant_research(...)` as its deterministic quantitative tool.
- Quant output, prediction validity, signal, conviction, evaluation metadata, and research record come from the teammate's real module.

### Temporary adapters
- The teammate data-pipeline branch still contains a short-window hourly prototype. Separately, the integration test now retrieves 365 days of daily CoinGecko market data, but that history is still insufficient for the current default Quant walk-forward configuration.
- `CsvMarketDataProvider` defines the contract for the future merged daily market dataset.
- `EmptyOnchainProvider` explicitly returns no on-chain data rather than fabricating it.
- `DisabledBlockchainSubmitter` explicitly returns `not_configured`; it never fabricates a transaction hash.
- `deterministic_interpretation` is a safe formatter until the team selects/configures an LLM API. It only repeats quantitative outputs.

## Data contract expected by the agent

Daily DataFrame, ascending `DatetimeIndex`:
- required: `prices`
- optional: `market_caps`, `total_volumes`, `high`, `low`

The quant module currently needs a long enough history for its default configuration (`min_train_size=250`, validation=60, 5 folds, embargo=5), so the existing 14-day hourly data is not sufficient.

## Current data limitation: historical coverage

The CoinGecko Demo API integration has been tested successfully for BTC, ETH, and SOL. For each asset, the current setup retrieves 365 daily market observations.

After the existing feature-engineering pipeline is applied and the 5-day forward-return target is constructed, approximately **300 usable supervised samples** remain for each asset.

The current walk-forward validation configuration requires at least **345 usable samples**:

- Minimum training size: `250`
- Validation size: `60`
- Embargo: `5`
- Number of folds: `5`

Current observed result:

```text
BTC: 300 usable samples -> insufficient
ETH: 300 usable samples -> insufficient
SOL: 300 usable samples -> insufficient
Required: 345 usable samples
```

Therefore, the current market-data acquisition path is working, but the full walk-forward quantitative evaluation is blocked by insufficient historical coverage under the current validation configuration.

Possible next steps are:

1. Extend the historical market-data coverage with an additional data source; or
2. Revisit the walk-forward validation configuration after team discussion.

The validation parameters have **not** been relaxed solely to make the pipeline run.

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Offline integration smoke test (does not need LangGraph):

```bash
python examples/demo_with_synthetic_data.py
```

Production LangGraph path:

```python
from agent.adapters import CsvMarketDataProvider
from agent.runner import run_agent
from agent.tools import ToolRegistry

tools = ToolRegistry(
    market_provider=CsvMarketDataProvider("data/{asset}_daily.csv")
)
state = run_agent("bitcoin", tools)
```

## Next team interfaces needed

1. Data teammate: stable daily historical market provider/file for BTC/ETH/SOL, preferably several years, plus on-chain bundle/provider.
2. Blockchain work: deployed contract ABI/address + RPC/network configuration, then replace `DisabledBlockchainSubmitter` with a Web3 implementation.
3. LLM choice/API: replace `deterministic_interpretation` with structured-output interpretation while prohibiting invention of numerical results.

## CoinGecko API key

The project root contains a local `.env` file. Paste your replacement Demo API key into `COINGECKO_API_KEY=`. The key is loaded with `python-dotenv`; `.env` is excluded by `.gitignore`. See `API_KEY_SETUP.md`.
