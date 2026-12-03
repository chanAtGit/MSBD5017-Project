# Response to TA comments

We changed the main target from a five-day return to the next five-minute
return. The agent now fetches five-minute Binance bars and compares a
price-only baseline with a price-plus-on-chain model on the same chronological,
purged walk-forward folds. We report out-of-sample MAE, RMSE, directional
accuracy, Rank IC, a Diebold-Mariano test and block-bootstrap confidence
intervals.

On-chain inputs are not assumed to improve the decision. The enhanced model is
used only if it shows statistically supported improvements in both forecast
error and directional accuracy. If that test fails, the agent keeps the
price-only baseline and reports that no reliable incremental signal has yet
been established. This prevents a small or unstable in-sample improvement from
being presented as a real result.

For provider limits, market history is cached, downloaded in small pages and
retried with exponential backoff after throttling or transient server errors.
The current historical on-chain path uses curated, timestamped CSV data and an
optional DEX source. When an RPC history adapter is added, it will use the same
rules: check the endpoint's historical-access limits, query bounded block
ranges, cache completed ranges and retry rate-limited requests.

The agent generates a signal, strategy specification and backtest artifacts for
human review. It does not place live trades. It also creates a tamper-evident
SHA-256 audit record; sending that hash to an EVM testnet remains an explicit,
optional step.

