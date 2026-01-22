"""
Momentum Strategy Backtester
----------------------------
This script demonstrates a classic cross-sectional momentum strategy that
selects the top performers over the past 12 months, rebalances monthly,
and compares the resulting equity curve against SPY. Extensive comments
connect the financial intuition, the underlying math, and the Pythonic
implementation choices. To stay offline-friendly, it loads prices from local
CSV files and will generate synthetic data if none are present.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fetch_data(
    symbols: Iterable[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    data_dir: str | Path = "data",
    wide_filename: str = "prices.csv",
) -> pd.DataFrame:
    """
    Load adjusted close prices from local CSV files (no internet required).

    Financial concept:
        Uses adjusted closes to incorporate splits/dividends so momentum ranks
        reflect total return. Local files remove dependence on live data feeds.

    Mathematical operation:
        Returns a wide DataFrame of price levels. Later logic converts these
        levels into ratios/percentage returns to compute momentum and PnL.

    Algorithmic/Pythonic logic:
        - Looks for per-ticker files: data/<TICKER>.csv with columns Date, Adj Close.
        - If missing, looks for a wide file: data/prices.csv with Date index and
          one column per ticker.
        - If nothing is found, generates synthetic GBM-style prices so the
          pipeline remains runnable offline and saves them for reuse.
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    series_list = []
    missing = []

    # First preference: one file per ticker.
    for ticker in symbols:
        ticker_path = data_path / f"{ticker}.csv"
        if ticker_path.exists():
            df = pd.read_csv(ticker_path, parse_dates=["Date"])
            df = df.set_index("Date").sort_index()
            col = "Adj Close" if "Adj Close" in df.columns else df.columns[0]
            series = df[col].rename(ticker)
            # Clip to requested window to keep alignment clean.
            series = series.loc[(series.index >= start) & (series.index <= end)]
            if not series.dropna().empty:
                series_list.append(series)
                continue
        missing.append(ticker)

    price_df = pd.concat(series_list, axis=1) if series_list else pd.DataFrame()

    # Second preference: a single wide file with all tickers.
    wide_path = data_path / wide_filename
    if wide_path.exists():
        wide = pd.read_csv(wide_path, parse_dates=["Date"]).set_index("Date").sort_index()
        wide = wide.loc[(wide.index >= start) & (wide.index <= end)]
        # Add any symbols not already present from per-ticker files.
        needed = [sym for sym in symbols if sym not in price_df.columns]
        available = [sym for sym in needed if sym in wide.columns]
        if available:
            price_df = pd.concat([price_df, wide[available]], axis=1)
            missing = [sym for sym in missing if sym not in available]

    # If still missing, generate synthetic data so the example runs offline.
    if price_df.empty or missing:
        synthetic = _generate_synthetic_prices(symbols, start, end)
        if price_df.empty:
            price_df = synthetic
        else:
            # Preserve any real data already loaded and fill gaps with synthetic.
            gap_symbols = [sym for sym in symbols if sym not in price_df.columns]
            price_df = pd.concat([price_df, synthetic[gap_symbols]], axis=1)
        # Persist for reproducibility and future runs.
        synthetic.to_csv(wide_path, index_label="Date")
        print(
            "Info: using locally generated synthetic prices (saved to data/prices.csv); "
            "replace with real adjusted closes for production use."
        )

    # Drop any rows where every asset is NaN (e.g., holidays).
    price_df = price_df.dropna(how="all")
    return price_df


def _generate_synthetic_prices(
    symbols: Iterable[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create a synthetic price panel (geometric Brownian motion) for offline demos.

    Financial concept:
        Synthetic paths mimic trending/volatile assets so the momentum signal
        produces non-trivial rankings, purely for illustration.

    Mathematical operation:
        Simulates log returns ~ N(mu*dt, sigma*sqrt(dt)) and exponentiates their
        cumulative sum: P_t = P_0 * exp(sum(log returns)).

    Algorithmic/Pythonic logic:
        Uses numpy's Generator for reproducibility and vectorized operations
        across the date index; avoids Python loops over dates.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="B")
    n = len(dates)
    prices = {}
    for idx, ticker in enumerate(symbols):
        mu = 0.08 + 0.01 * rng.standard_normal()  # drift varies slightly per asset
        sigma = 0.20 + 0.05 * rng.random()        # volatility varies per asset
        dt_frac = 1 / 252
        shocks = rng.normal((mu - 0.5 * sigma**2) * dt_frac, sigma * np.sqrt(dt_frac), size=n)
        path = 100 * np.exp(np.cumsum(shocks))
        prices[ticker] = path
    return pd.DataFrame(prices, index=dates)


def calculate_momentum(prices: pd.DataFrame, lookback: int = 252) -> pd.DataFrame:
    """
    Compute trailing total return over the lookback window as the momentum signal.

    Financial concept:
        Cross-sectional momentum (Jegadeesh and Titman, 1993) ranks assets by
        their past performance, assuming winners persist over intermediate
        horizons. We use a 12-month horizon (~252 trading days), a common choice
        in academic and practitioner literature.

    Mathematical operation:
        Total return = P_t / P_{t-lookback} - 1. This ratio encodes compound
        growth over the period. Using a shift ensures we only use prices
        available at time t, avoiding look-ahead.

    Algorithmic/Pythonic logic:
        Vectorized division across the DataFrame leverages pandas' alignment
        on dates. Using .shift(lookback) moves the denominator back in time,
        eliminating look-ahead bias while keeping the code concise.
    """
    # Align prices with their lookback counterpart; shift introduces NaNs for early dates.
    trailing_return = prices / prices.shift(lookback) - 1.0
    # Any incomplete lookback windows remain NaN; downstream ranking will ignore them.
    return trailing_return


def generate_signals(
    prices: pd.DataFrame,
    lookback: int = 252,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Create monthly rebalance signals selecting the top N momentum names.

    Financial concept:
        The strategy holds the highest-momentum assets and refreshes the
        portfolio monthly, a cadence often used to balance responsiveness
        and turnover costs.

    Mathematical operation:
        For each rebalance date, rank assets by their trailing return and set
        a binary indicator (1 = included, 0 = excluded) for the top N. The
        resulting matrix encodes portfolio membership through time.

    Algorithmic/Pythonic logic:
        - We sample momentum on month-end dates via resample('M').last() to
          mimic institutional month-end rebalances.
        - The selection uses nlargest to avoid explicit loops and remains
          vectorized across assets.
        - Signals are forward-filled and shifted by one day to avoid trading
          on information from the same close (prevents look-ahead bias).
    """
    momentum = calculate_momentum(prices, lookback=lookback)

    # Month-end dates anchor the rebalance schedule (last available trading day each month).
    rebalance_dates = prices.resample("M").last().index

    # Select top performers on each rebalance date without an explicit Python loop.
    # Use resample to align momentum to month-end labels, avoiding missing-label lookups.
    momentum_month_end = momentum.resample("M").last().loc[rebalance_dates]
    # Handle dates with insufficient history (all NaNs) gracefully by returning NaN.
    def _threshold(row: pd.Series) -> float:
        cleaned = row.dropna()
        if cleaned.empty:
            return np.nan
        n_best = cleaned.nlargest(min(top_n, len(cleaned)))
        return n_best.iloc[-1]

    top_n_threshold = momentum_month_end.apply(_threshold, axis=1)
    raw_signals = (momentum_month_end.ge(top_n_threshold, axis=0)).astype(int)

    # Expand signals to daily frequency, holding positions constant between rebalances.
    signals = raw_signals.reindex(prices.index).ffill()

    # Shift by one day so trades execute after the signal is observed (no look-ahead).
    signals = signals.shift(1).fillna(0)
    return signals


def backtest_strategy(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    cost_bps: float = 10.0,
) -> pd.Series:
    """
    Compute daily strategy returns with equal weighting and transaction costs.

    Financial concept:
        The portfolio holds all signaled assets with equal weights. Turnover
        incurs costs (here 10 basis points per one-way trade), reducing the
        realized return and reflecting real-world frictions.

    Mathematical operation:
        Daily portfolio return = sum_i (w_i,t * r_i,t) - turnover_t * cost.
        Turnover is the L1 change in weights from t-1 to t, approximating the
        traded dollar fraction.

    Algorithmic/Pythonic logic:
        - pct_change computes vectorized simple returns for all assets.
        - Weights are normalized row-wise; replacing zeros avoids division
          by zero when no assets qualify.
        - Turnover uses absolute weight differences to capture both buys and
          sells. Costs scale by basis points (bps -> decimal via /10000).
    """
    asset_returns = prices.pct_change().fillna(0)

    # Convert binary signals to equal weights; handle dates with zero selections.
    holdings_count = signals.sum(axis=1).replace(0, np.nan)
    weights = signals.div(holdings_count, axis=0).fillna(0)

    # Gross portfolio return is the weighted sum of asset returns.
    gross_returns = (weights * asset_returns).sum(axis=1)

    # Turnover approximated by day-to-day changes in weights (both buys and sells).
    turnover = (weights - weights.shift(1).fillna(0)).abs().sum(axis=1)
    transaction_cost_rate = cost_bps / 10000.0
    transaction_costs = turnover * transaction_cost_rate

    net_returns = gross_returns - transaction_costs
    return net_returns


def analyze_performance(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> None:
    """
    Print performance metrics and plot cumulative equity curves versus a benchmark.

    Financial concept:
        Reports total and annualized returns, risk (volatility), risk-adjusted
        performance (Sharpe), and drawdown. Comparing against SPY provides a
        market-relative view.

    Mathematical operation:
        - Total return = product(1 + r_t) - 1.
        - Annualized return compounds total return over 252 trading days.
        - Annualized volatility = std(r_t) * sqrt(252).
        - Sharpe ratio = mean(r_t) / std(r_t) * sqrt(252) with zero risk-free rate.
        - Maximum drawdown = min((cum / rolling_max) - 1).

    Algorithmic/Pythonic logic:
        Cumulative returns use vectorized cumulative products. Rolling maximum
        enables efficient drawdown tracking without explicit loops. matplotlib
        handles the visualization with aligned indices to ensure fair comparison.
    """
    # Align indices to ensure fair comparison period.
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner")
    aligned.columns = ["strategy", "benchmark"]

    strat = aligned["strategy"]
    bench = aligned["benchmark"]

    def _performance_stats(returns: pd.Series) -> Tuple[float, float, float, float, float]:
        total_return = (1 + returns).prod() - 1
        ann_return = (1 + total_return) ** (252 / len(returns)) - 1
        ann_vol = returns.std() * np.sqrt(252)
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() != 0 else np.nan
        cum = (1 + returns).cumprod()
        running_max = cum.cummax()
        max_drawdown = ((cum / running_max) - 1).min()
        return total_return, ann_return, ann_vol, sharpe, max_drawdown

    strat_stats = _performance_stats(strat)
    bench_stats = _performance_stats(bench)

    metrics = pd.DataFrame(
        [strat_stats, bench_stats],
        index=["Strategy", "SPY Benchmark"],
        columns=[
            "Total Return",
            "Annualized Return",
            "Annualized Volatility",
            "Sharpe Ratio",
            "Max Drawdown",
        ],
    )

    print("\nPerformance Metrics:")
    display = metrics.copy()
    percent_cols = ["Total Return", "Annualized Return", "Annualized Volatility", "Max Drawdown"]
    display[percent_cols] = display[percent_cols].apply(lambda col: col.map(lambda x: f"{x:.2%}"))
    display["Sharpe Ratio"] = display["Sharpe Ratio"].map(lambda x: f"{x:.2f}")
    print(display)

    # Plot cumulative performance.
    cum_df = (1 + aligned).cumprod()
    plt.figure(figsize=(10, 6))
    plt.plot(cum_df.index, cum_df["strategy"], label="Momentum Strategy")
    plt.plot(cum_df.index, cum_df["benchmark"], label="SPY Benchmark", linestyle="--")
    plt.title("Momentum Strategy vs. SPY")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Run the full data fetch, signal generation, backtest, and analysis pipeline."""
    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.DateOffset(years=3)

    # Universe omits the benchmark to avoid contaminating the ranking.
    # Note: This static list ignores survivorship bias; real studies use
    # point-in-time constituents to avoid overstating performance.
    universe = [
        "AAPL",
        "MSFT",
        "GOOGL",
        "AMZN",
        "META",
        "TSLA",
        "JPM",
        "BAC",
        "WMT",
        "HD",
        "NVDA",
        "XOM",
        "CVX",
        "NFLX",
        "ADBE",
        "AVGO",
        "UNH",
        "V",
        "MA",
        "PFE",
    ]
    benchmark = "SPY"

    all_symbols = universe + [benchmark]

    try:
        prices = fetch_data(all_symbols, start=start_date, end=end_date)
    except Exception as exc:
        print(f"Data load failed: {exc}")
        print("Tip: place CSVs in data/<TICKER>.csv or data/prices.csv (Date, Adj Close columns) and re-run.")
        return

    # Separate the benchmark and strategy universe for clarity.
    benchmark_prices = prices[benchmark]
    strategy_prices = prices[universe]

    top_n = min(5, strategy_prices.shape[1])
    if top_n == 0:
        raise ValueError("No strategy tickers downloaded; cannot proceed with signal generation.")

    signals = generate_signals(strategy_prices, lookback=252, top_n=top_n)
    strategy_returns = backtest_strategy(strategy_prices, signals, cost_bps=10.0)

    benchmark_returns = benchmark_prices.pct_change().fillna(0)

    analyze_performance(strategy_returns, benchmark_returns)


if __name__ == "__main__":
    main()
