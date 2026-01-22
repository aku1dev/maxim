# Algorithmic Momentum Strategy: From Backtester to Macro-Quant Framework

## Project Overview
This repository documents a hands-on journey from a foundational cross-sectional momentum backtester into a theoretical global macro-systematic framework. The goal is to bridge practical algorithmic trading with behavioral overlays and real-value accounting, illustrating how a simple factor can evolve into a multi-layer macro model.

## Core Implementation: Momentum Backtester
The production-style Python backtester lives in `momentum_backtester.py` and implements a classic 12‑month momentum strategy with monthly rebalances.

- `fetch_data()`: Loads adjusted closes from local CSVs; falls back to a synthetic geometric Brownian motion generator for offline development, ensuring reproducibility without live APIs.
- `calculate_momentum(prices, lookback=252)`: Momentum signal via `prices / prices.shift(lookback) - 1.0` (Jegadeesh–Titman 12‑month total return). The shift is critical to avoid look-ahead bias.
- `generate_signals(prices, lookback=252, top_n=5)`: Ranks assets by momentum at month-end, selects the top `top_n`, and shifts signals by one day to enforce a trading lag.
- `backtest_strategy(prices, signals, cost_bps=10.0)`: Equal-weight portfolio with 10 bps per-trade costs to model realistic friction.
- `analyze_performance()`: Compares the strategy to SPY, reporting Sharpe, annualized return/volatility, total return, and max drawdown with an equity-curve plot.

### Quickstart (offline-friendly)
1) Place CSVs in `data/<TICKER>.csv` (columns: `Date, Adj Close`) or a wide `data/prices.csv` (Date index + ticker columns).  
2) Run `python3 momentum_backtester.py`.  
3) If no data is present, the script auto-generates synthetic prices, saves them to `data/prices.csv`, and runs end-to-end.

## Critical Limitations & Conceptual Evolution
| Concern | Implication for Model | Conceptual Response |
| --- | --- | --- |
| Volatility & Regime Change | Fixed parameters can fail in crises or shifts. | Non-stationarity; consider regime-switching or robust optimization. |
| Ignoring Market Sentiment | Misses fear/greed dynamics. | Behavioral finance overlay; measurable sentiment factors. |
| Rational-Investor Assumption | Markets are psychological; anomalies persist. | Exploit anomalies (e.g., momentum) consciously. |
| Purchasing Power & Intrinsic Value | Nominal gains can mask real losses under FX debasement. | PPP/real-return anchors to adjust for currency/valuation effects. |

Key realization: pure price logic calculates numbers, not value—adding sentiment alone still omits purchasing power.

## Proposed Multi-Layer Macro-Quant Framework
An integrated architecture combining factor investing, behavioral finance, and international macroeconomics.

```mermaid
flowchart LR
    subgraph A[Phase 1: Core Alpha Signal]
        A1[Price Data] --> A2[Pure Momentum Factor]
    end
    subgraph B[Phase 2: Market Reality Layers]
        B1[Sentiment Data e.g., VIX] --> B2[Volatility/Sentiment Overlay]
        B3[Macro Data e.g., Commodity Prices] --> B4[PPP/Real-Value Advisory Trigger]
    end
    subgraph C[Phase 3: Unified Execution]
        B2 & B4 --> C1[Dynamic Signal Integrator]
        A2 --> C1
        C1 --> C2[Real-Return Adjusted Backtest]
    end
```

### Layer Definitions
- **Layer 1: Pure Signal** — `calculate_momentum()`; foundational alpha hypothesis.
- **Layer 2: Behavioral Overlay** — Sentiment filter (e.g., VIX) to down-weight or null signals in high-fear regimes.
- **Layer 3: Fundamental Anchor (PPP Proxy)** — Tradable proxies for real value:
  - Currency view: `Metal_Price_in_Currency / Metal_Price_in_USD`.
  - Equity view: `Stock_Price / Commodity_Index_Price`.
  Acts as a veto/confidence modifier to avoid nominal gains in debasing currencies.
- **Layer 4: Meta-Model Integrator** — Combines momentum, sentiment, and PPP into final tradable signals.

## Validation Touchpoints
- Sentiment-filtered momentum: A 2025 PLOS ONE study on momentum-based sentiment characteristic vectors showed Sharpe improvements from sentiment screens.
- Multi-factor practice: Research Affiliates and similar shops combine momentum, value, and carry to diversify risk.
- Macro anchors: Systematic global macro funds use PPP and real exchange-rate deviations for currency/asset allocation tilts.

## Suggested Project Layout
```
.
├── momentum_backtester.py     # Core momentum backtester
├── data/                      # Price CSVs (or synthetic fallback written here)
├── layers/
│   ├── sentiment_overlay.py   # VIX-based filter module (future)
│   └── valuation_anchor.py    # Commodity-PPP proxy module (future)
├── research/
│   └── project_evolution.md   # Narrative of model evolution
└── README.md
```

## Future Development Roadmap
- Implement the VIX filter; measure drawdown/risk-adjusted impacts.
- Build the commodity-based PPP proxy; test as a strategic veto across regimes.
- Develop the dynamic integrator; explore static vs. volatility- or regime-based weights.
- Publish a formal white paper documenting hypothesis, methodology, and empirical results.

## How to Contribute/Extend
- Drop real adjusted-close datasets into `data/` and rerun to test live hypotheses.
- Add sentiment and PPP modules under `layers/`, wiring them into the signal integrator.
- Share experiments in `research/project_evolution.md` to track design decisions and outcomes.
