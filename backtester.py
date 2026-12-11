"""
Backtesting engine: runs a strategy's entry/exit rules over historical
data for one or more stocks, and reports performance stats.

Design choices (kept intentionally simple and transparent):
- One position at a time per stock (no pyramiding/scaling).
- Enters at the Close of the signal bar (a simplification -- in reality
  you'd enter next-day open; see README for why this matters).
- No brokerage/slippage/taxes modeled -- add a fixed haircut per trade
  in EFFECTIVE terms if you want a more conservative estimate (see
  `cost_pct` parameter).
"""

import pandas as pd
import numpy as np


def backtest_strategy(df: pd.DataFrame, entry_fn, exit_fn, max_hold: int = 15,
                       cost_pct: float = 0.001) -> dict:
    """
    Runs one strategy over one stock's prepared DataFrame.

    cost_pct: round-trip cost assumption (brokerage+slippage+STT etc.)
              applied to each trade's return. Default 0.1% is a rough
              placeholder -- tune to your actual broker's costs.

    Returns a dict of trades + summary stats.
    """
    entries = entry_fn(df)
    trades = []
    i = 0
    n = len(df)
    while i < n:
        if entries.iloc[i]:
            entry_idx = i
            entry_price = df["Close"].iloc[entry_idx]
            entry_date = df.index[entry_idx]
            exit_idx = exit_fn(df, entry_idx, max_hold) if exit_fn.__code__.co_argcount >= 3 else exit_fn(df, entry_idx)
            exit_price = df["Close"].iloc[exit_idx]
            exit_date = df.index[exit_idx]
            raw_return = (exit_price - entry_price) / entry_price
            net_return = raw_return - cost_pct
            trades.append({
                "entry_date": entry_date,
                "exit_date": exit_date,
                "entry_price": round(float(entry_price), 2),
                "exit_price": round(float(exit_price), 2),
                "bars_held": exit_idx - entry_idx,
                "return_pct": round(net_return * 100, 2),
                "win": net_return > 0,
            })
            i = exit_idx + 1  # no overlapping trades
        else:
            i += 1

    if not trades:
        return {
            "trades": [], "num_trades": 0, "win_rate": None,
            "avg_return_pct": None, "avg_winner_pct": None, "avg_loser_pct": None,
            "max_drawdown_pct": None, "total_return_pct": None,
        }

    returns = [t["return_pct"] for t in trades]
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r <= 0]

    equity = np.cumprod([1 + r / 100 for r in returns])
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    max_dd = float(drawdowns.min()) * 100 if len(drawdowns) else 0.0

    total_return = (float(equity[-1]) - 1) * 100 if len(equity) else 0.0

    return {
        "trades": trades,
        "num_trades": len(trades),
        "win_rate": round(100 * len(wins) / len(trades), 1),
        "avg_return_pct": round(float(np.mean(returns)), 2),
        "avg_winner_pct": round(float(np.mean(wins)), 2) if wins else None,
        "avg_loser_pct": round(float(np.mean(losses)), 2) if losses else None,
        "max_drawdown_pct": round(max_dd, 2),
        "total_return_pct": round(total_return, 2),
    }


def backtest_universe(data: dict, strategy_name: str, max_hold: int = 15, cost_pct: float = 0.001) -> pd.DataFrame:
    """
    Runs one strategy across many stocks. `data` = {ticker: prepared_df}.
    Returns a summary DataFrame, one row per ticker, sorted by win_rate desc.
    """
    from strategies import STRATEGIES
    strat = STRATEGIES[strategy_name]
    rows = []
    for ticker, df in data.items():
        result = backtest_strategy(df, strat["entry"], strat["exit"], max_hold, cost_pct)
        rows.append({
            "ticker": ticker,
            "num_trades": result["num_trades"],
            "win_rate": result["win_rate"],
            "avg_return_pct": result["avg_return_pct"],
            "total_return_pct": result["total_return_pct"],
            "max_drawdown_pct": result["max_drawdown_pct"],
        })
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(
            by=["win_rate", "num_trades"], ascending=[False, False], na_position="last"
        ).reset_index(drop=True)
    return summary
