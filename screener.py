"""
Screener: checks the MOST RECENT bar of each stock against each
strategy's entry condition, so you get a "here's what qualifies right
now" list -- this is the "show me stocks which satisfy the strategy"
part of the tool.
"""

import pandas as pd
from strategies import STRATEGIES


def screen_universe(data: dict, strategy_names=None, lookback_bars: int = 1) -> pd.DataFrame:
    """
    data: {ticker: prepared_df}
    strategy_names: list of strategy keys to check, defaults to all.
    lookback_bars: how many of the most recent bars to check (1 = only
                   today/most-recent session; use >1 to catch signals
                   from the last few sessions too).

    Returns a DataFrame: ticker, strategy, signal_date, close, RSI14, etc.
    """
    if strategy_names is None:
        strategy_names = list(STRATEGIES.keys())

    rows = []
    for ticker, df in data.items():
        if df.empty:
            continue
        recent = df.iloc[-lookback_bars:]
        for strat_name in strategy_names:
            entry_fn = STRATEGIES[strat_name]["entry"]
            signals = entry_fn(df).iloc[-lookback_bars:]
            for date, fired in signals.items():
                if fired:
                    row = recent.loc[date]
                    rows.append({
                        "ticker": ticker,
                        "strategy": strat_name,
                        "signal_date": date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date),
                        "close": round(float(row["Close"]), 2),
                        "RSI14": round(float(row["RSI14"]), 1) if pd.notna(row["RSI14"]) else None,
                        "volume": int(row["Volume"]),
                    })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(by=["strategy", "ticker"]).reset_index(drop=True)
    return out
