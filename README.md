# MSBD5017-Project
### The repository for the MSBD5017 Project: Blockchain-Native AI Research Agent for On-Chain Crypto Quantitative Analysis. 

## Core Research Question
To what extent can an AI agent extract incremental predictive information from on-chain indicators for five-day forward returns of BTC, ETH, and SOL beyond what price-based factors can capture, and does this predictive value vary across market-volatility regimes?

## Project Boundaries
- Assets: Bitcoin (BTC), Ethereum (ETH), and Solana (SOL) only.
- Frequency & Target: Daily data with five-day forward returns as the sole prediction target.
Data: 
- Market data: OHLCV, market capitalization, and liquidity metrics.
On-chain data: Exchange net flows, stablecoin supply/liquidity, DEX activity, and whale transactions.
- Research Focus: Compare a market-based benchmark with models incorporating on-chain indicators to test their incremental out-of-sample predictive value, including differences across volatility regimes.
Scope Exclusions: No real-money trading, automated execution, portfolio management, or guaranteed investment returns.

## Planned Deliverables
- Quantitative Research Pipeline: Integrate and standardize market and on-chain data, construct relevant features, and evaluate predictive performance using time-series-aware out-of-sample testing. 
- AI Research Agent: Build a LangGraph-based workflow that automates data retrieval, validation, quantitative analysis, regime analysis, and research interpretation. 
- Structured Research Output: Generate five-day return predictions, directional signals, conviction scores ([-1,+1]), key contributing factors, and quantitative risk indicators. 
- Blockchain Audit Trail: Hash key research inputs and outputs and anchor them to an EVM testnet, creating a verifiable and tamper-evident record of each research run. 
- Streamlit Dashboard: Present market conditions, on-chain indicators, model results, regime analysis, and AI-generated research insights in a user-friendly interface. 


### MSBD5017 课程项目代码库: 用于链上加密货币量化分析的区块链原生 AI 研究智能体。
## 核心研究问题
人工智能（AI）智能体能否从链上指标中提取出超越“基于价格的因素”所能涵盖的增量预测信息，从而预测 BTC、ETH 和 SOL 的五日远期收益率？此外，这种预测价值是否会随市场波动率区间的不同而发生变化？

## 项目边界
- 资产：仅限比特币 (BTC)、以太坊 (ETH) 和 Solana (SOL)。
- 频率与目标：采用日频数据，以“五日远期收益率”作为唯一的预测目标。
- 数据：
    - 市场数据：OHLCV（开盘价、最高价、最低价、收盘价、成交量）、市值及流动性指标。
    - 链上数据：交易所净流量、稳定币供应量/流动性、去中心化交易所 (DEX) 活跃度以及“鲸鱼”（大额）交易。
- 研究重点：对比“基于市场的基准模型”与“融合链上指标的模型”，测试后者在样本外（out-of-sample）预测中的增量价值，并分析其在不同市场波动率区间下的表现差异。
- 排除范围：不涉及实盘交易、自动化执行、投资组合管理，也不提供任何投资收益保证。

## 计划交付成果
- 量化研究流程：整合并标准化市场数据与链上数据，构建相关特征，并通过考虑时间序列特性的样本外测试来评估预测性能。
- AI 研究智能体：构建基于 LangGraph 的工作流，实现数据获取、验证、量化分析、市场区间分析及研究解读的自动化。
- 结构化研究产出：生成五日收益率预测、方向性信号、置信度评分（范围：[-1, +1]）、关键影响因素以及量化风险指标。
- 区块链审计追踪：将关键研究输入与输出进行哈希处理，并锚定至 EVM 测试网，从而为每次研究运行创建可验证且防篡改的记录。
- Streamlit 仪表盘：通过用户友好的界面，展示市场状况、链上指标、模型结果、市场区间分析以及由 AI 生成的研究洞察。
