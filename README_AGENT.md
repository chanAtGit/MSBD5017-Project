# MSBD5017 Blockchain-Native Crypto Research Agent — Integrated Final Build

This repository combines the team's latest Quant tools with Yiming's Agent integration layer.
The target assets are **BTC, ETH and SOL** and the primary research target is **5-day forward return**.

## What is implemented

The end-to-end path is now:

```text
User/CLI asset request
      ↓
Planner selects next tool
      ↓
Fetch market data (CoinGecko Demo or cached CSV)
      ↓
Best-effort on-chain loader (curated CSV; optional DEX API)
      ↓
Validate data
      ↓
Quant Tool
  - point-in-time features
  - purged walk-forward validation
  - Ridge baseline / enhanced model when on-chain data exists
  - OOS MAE / RMSE / directional accuracy / Rank IC
  - validation-selected signal threshold
  - conviction score
      ↓
Interpretation
  - deterministic fallback by default
  - optional OpenRouter LLM interpretation
  - LLM never recomputes Quant numbers
      ↓
Audit record (canonical JSON + SHA-256)
      ↓
Optional EVM testnet anchor
      ↓
Research report + JSON artifacts
```

The LangGraph graph uses a central planner node with **goal-driven dynamic tool selection**. The planner first interprets the user's request, selects a minimal allow-listed tool sequence, and then re-evaluates the state after every tool. This is not a fixed linear chain: a price lookup skips Quant and blockchain tools; a market-only forecast skips on-chain retrieval; an on-chain coverage request skips Quant; a full research request selects the full workflow. Every decision is recorded in `decision_trace`.

Two planner modes are available:

- `llm` (default when `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` are configured): the LLM proposes the tool sequence. The proposal is validated against an allow-list and dependency rules before execution. It cannot invoke unknown tools or submit a transaction unless `--submit-audit` was explicitly supplied.
- `rule_based` (safe fallback): used automatically when the LLM planner is unavailable/invalid, or explicitly with `--rule-planner`.


Available tools include `fetch_market_data`, `fetch_onchain_data`, `validate_data`, `run_quant`, `interpret`, `create_audit`, `submit_audit`, `summarize_market`, and `summarize_onchain`.

## Current project status

- CoinGecko 365 daily bars: supported.
- Default Quant design: `min_train=180`, `val=40`, `embargo=5`, `n_folds=5`.
- 365 raw daily bars typically produce 300 usable samples; Gate B requires 255.
- Market-only baseline: fully runnable.
- Enhanced on-chain model: runnable **when real on-chain series are supplied**. The shared teammate snapshot still does not contain curated exchange-flow/stablecoin/whale history, so the agent correctly marks the incremental on-chain question as unavailable instead of fabricating data.
- LLM interpretation: optional OpenRouter adapter + deterministic fallback.
- Blockchain: local audit hashing is always available; real EVM submission is opt-in and never fabricates a tx hash.

## Python version

The user's current Mac environment is Python 3.9. Therefore `requirements.txt` pins `langgraph==0.2.76`, which supports Python 3.9. Current LangGraph 1.x requires Python 3.10+.

## Install

From the project root:

```bash
python3 -m pip install -r requirements.txt
```

Keep your existing `.env`. Never commit it.

Minimum live-data configuration:

```env
COINGECKO_API_KEY=...
```

Optional DeepSeek/OpenRouter interpretation:

```env
OPENROUTER_API_KEY=...
OPENROUTER_MODEL=provider/model-slug
```

Optional EVM testnet anchoring:

```env
EVM_RPC_URL=...
EVM_PRIVATE_KEY=0x...
AUDIT_CONTRACT_ADDRESS=0x...
EVM_CHAIN_ID=11155111
```

## Run the Agent

### Use existing cached CoinGecko CSV

```bash
python3 -m agent.runner bitcoin --offline
python3 -m agent.runner ethereum --offline
python3 -m agent.runner solana --offline
```

### Fetch fresh CoinGecko data

```bash
python3 -m agent.runner bitcoin
```


### Goal-driven tool selection

```bash
# A price question selects only market fetch + market summary (no Quant / audit)
python3 -m agent.runner bitcoin --offline --request "What is the current BTC price?"

# A market-only baseline forecast skips the on-chain provider
python3 -m agent.runner bitcoin --offline --request "Run a market-only baseline forecast"

# An enhanced research request selects market + on-chain + Quant + interpretation + local audit
python3 -m agent.runner bitcoin --offline --request "Analyze BTC with on-chain data and forecast returns"

# LLM planner is automatic when DEEPSEEK_API_KEY (recommended) or OPENROUTER_API_KEY + OPENROUTER_MODEL are in .env
python3 -m agent.runner bitcoin --offline --request "Analyze BTC with on-chain data" --llm

# Optional: force deterministic planning for debugging
python3 -m agent.runner bitcoin --offline --request "Analyze BTC" --rule-planner
```

The selected sequence is printed at the start of each run and persisted in `agent_state.json`. The LLM planner only chooses from the allow-listed tool catalog; quantitative calculations remain deterministic. Real EVM submission remains separately opt-in with `--submit-audit`.

### Enable LLM interpretation

```bash
python3 -m agent.runner bitcoin --llm
```

If OpenRouter fails, the agent keeps the valid Quant result and automatically falls back to the deterministic interpretation layer.

### Submit the audit hash to an EVM testnet

Deployment is deliberately separate from research execution. First deploy `blockchain/ResearchAudit.sol` and fill the three EVM values in `.env`, then explicitly opt in:

```bash
python3 -m agent.runner bitcoin --llm --submit-audit
```

Without `--submit-audit`, the project still creates a reproducible local SHA-256 audit record but sends no transaction.

## Output

Each run writes a folder under:

```text
data/results/agent/<asset>/<run_id>/
```

containing:

```text
research_record.json   # deterministic Quant output
agent_state.json       # interpretation, audit status, decision trace
research_report.md     # human-readable final report
```

## Numerical stability patch

The user's real BTC/ETH/SOL run produced repeated sklearn `matmul` overflow warnings. The integrated build does not hide these warnings. The model pipeline now:

1. converts model matrices to finite `float64`;
2. rejects NaN/Inf at model entry;
3. clips only pathological magnitudes (`|x| > 1e6`) before scaling;
4. standardises inside each training fold;
5. uses Ridge's iterative `lsqr` solver instead of a less stable normal-equation path.

The safety transform is inside the fold pipeline and does not use test/future information.

## Tests

```bash
python3 -m pytest -q
```

The integrated build currently passes **42 tests**, including leakage guards, Quant contracts, 365-bar sample sufficiency, Agent-to-audit integration, LLM-failure fallback, goal-driven tool selection, LLM-plan allow-list/dependency validation, market-only routing, on-chain-only routing, and pathological numerical-input safety.

For a network-free demo:

```bash
python3 examples/demo_end_to_end_offline.py
```

This runs synthetic market data through Quant → interpretation → audit hash and demonstrates the complete planner trace without pretending to submit a blockchain transaction.

## Important design boundary

The deterministic Python Quant layer owns all calculations and hashing. The LLM is only allowed to interpret a compact digest of those results. This prevents an LLM from silently changing returns, metrics, signals or audit hashes and keeps the project reproducible enough for a course evaluation.
