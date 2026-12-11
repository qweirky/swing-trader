"""
Feature engineering for ML + rule search.

Key design principle: features must be NORMALIZED so they're comparable
across stocks of different price levels and volatility. Raw "Close" or
raw "SMA50" is useless for a model trained across many stocks -- a
Rs.50 stock and a Rs.5000 stock need features on the same scale.

Every feature here is either:
- already bounded (RSI is 0-100)
- a ratio/percentage (price relative to a moving average)
- a rate of change

IMPORTANT -- no lookahead: every feature at row t uses only data
available up to and including bar t. This is what makes the later
train/test split honest.
"""

import pandas as pd
import numpy as np


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df: output of prepare.prepare() -- OHLCV + indicators + patterns.
    Returns a new DataFrame of engineered features, same index as df.
    """
    f = pd.DataFrame(index=df.index)

    close = df["Close"]

    # --- Momentum / oscillators (already bounded or naturally scaled) ---
    f["rsi14"] = df["RSI14"]
    f["rsi14_chg_3"] = df["RSI14"].diff(3)  # is RSI rising or falling
    f["macd_hist_norm"] = df["MACD_Hist"] / close  # normalize by price level

    # --- Price relative to moving averages (%, comparable across stocks) ---
    f["dist_sma20_pct"] = (close - df["SMA20"]) / df["SMA20"] * 100
    f["dist_sma50_pct"] = (close - df["SMA50"]) / df["SMA50"] * 100
    f["dist_sma200_pct"] = (close - df["SMA200"]) / df["SMA200"] * 100
    f["sma20_vs_sma50_pct"] = (df["SMA20"] - df["SMA50"]) / df["SMA50"] * 100

    # --- Bollinger %B: 0 = at lower band, 1 = at upper band ---
    band_width = (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
    f["bb_percent_b"] = (close - df["BB_Lower"]) / band_width

    # --- Volatility, normalized by price ---
    f["atr_pct"] = df["ATR14"] / close * 100

    # --- Volume, relative to its own recent average ---
    f["vol_ratio"] = df["Volume"] / df["VolAvg20"].replace(0, np.nan)

    # --- Recent returns (momentum over different lookbacks) ---
    for n in [1, 3, 5, 10, 20]:
        f[f"return_{n}d_pct"] = close.pct_change(n) * 100

    # --- Candlestick pattern flags (already boolean -> cast to int) ---
    f["bullish_engulfing"] = df["BullishEngulfing"].astype(int)
    f["bearish_engulfing"] = df["BearishEngulfing"].astype(int)
    f["hammer"] = df["Hammer"].astype(int)
    f["doji"] = df["Doji"].astype(int)
    f["breakout20"] = df["Breakout20"].astype(int)
    f["breakdown20"] = df["Breakdown20"].astype(int)

    # --- Distance from recent high/low (52-bar ~ quarter-year proxy) ---
    rolling_high = df["High"].rolling(52).max()
    rolling_low = df["Low"].rolling(52).min()
    f["dist_from_52w_high_pct"] = (close - rolling_high) / rolling_high * 100
    f["dist_from_52w_low_pct"] = (close - rolling_low) / rolling_low * 100

    return f


FEATURE_COLUMNS = None  # populated lazily below for convenience


def get_feature_columns() -> list:
    """Returns the list of feature column names build_features() produces."""
    global FEATURE_COLUMNS
    if FEATURE_COLUMNS is None:
        # Build off a tiny dummy frame just to read off the columns
        import prepare as _prepare
        dummy_idx = pd.date_range("2020-01-01", periods=260, freq="B")
        dummy = pd.DataFrame({
            "Open": np.linspace(100, 120, 260),
            "High": np.linspace(101, 121, 260),
            "Low": np.linspace(99, 119, 260),
            "Close": np.linspace(100, 120, 260),
            "Volume": np.full(260, 100000),
        }, index=dummy_idx)
        prepped = _prepare.prepare(dummy)
        feats = build_features(prepped)
        FEATURE_COLUMNS = list(feats.columns)
    return FEATURE_COLUMNS
