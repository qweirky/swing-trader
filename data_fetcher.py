"""
Fetches historical OHLCV data for NSE stocks using yfinance.

Notes on data source:
- yfinance pulls from Yahoo Finance, which mirrors NSE/BSE data with a
  15-20 min delay for intraday, but end-of-day (daily) data is accurate
  and free, which is what swing trading strategies need.
- Ticker format: "SYMBOL.NS" for NSE, "SYMBOL.BO" for BSE.
- If Yahoo data has gaps/quality issues for a stock, consider a paid
  source later (Zerodha Kite Connect, Upstox API, Global Datafeeds) --
  the rest of this toolkit doesn't care where the DataFrame comes from,
  as long as it has columns: Open, High, Low, Close, Volume indexed by date.
"""

import time
import pandas as pd
import yfinance as yf


def fetch_history(ticker: str, period: str = "2y", interval: str = "1d", retries: int = 2) -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a single ticker.

    period: how far back, e.g. "1y", "2y", "5y", "max"
    interval: bar size, e.g. "1d" (daily -- recommended for swing trading)
    """
    last_err = None
    for attempt in range(retries + 1):
        try:
            df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
            if df is None or df.empty:
                raise ValueError(f"No data returned for {ticker}")
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.dropna(inplace=True)
            df.index.name = "Date"
            return df
        except Exception as e:
            last_err = e
            time.sleep(1 + attempt)
    raise RuntimeError(f"Failed to fetch {ticker} after {retries + 1} attempts: {last_err}")


def fetch_many(tickers: list, period: str = "2y", interval: str = "1d") -> dict:
    """
    Fetch history for many tickers. Returns {ticker: DataFrame}.
    Skips tickers that fail, printing a warning, so one bad symbol
    doesn't kill the whole batch.
    """
    data = {}
    for t in tickers:
        try:
            data[t] = fetch_history(t, period=period, interval=interval)
        except Exception as e:
            print(f"  [skip] {t}: {e}")
    return data
