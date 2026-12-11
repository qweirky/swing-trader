"""
Price-action pattern detection: candlestick patterns, swing-based
support/resistance, and breakout/breakdown flags.
"""

import pandas as pd
import numpy as np


def _body(df):
    return (df["Close"] - df["Open"]).abs()


def _range(df):
    return (df["High"] - df["Low"]).replace(0, np.nan)


def is_bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    prev_open, prev_close = df["Open"].shift(1), df["Close"].shift(1)
    cur_open, cur_close = df["Open"], df["Close"]
    cond = (
        (prev_close < prev_open) &          # prev candle red
        (cur_close > cur_open) &            # cur candle green
        (cur_open <= prev_close) &
        (cur_close >= prev_open)
    )
    return cond.fillna(False)


def is_bearish_engulfing(df: pd.DataFrame) -> pd.Series:
    prev_open, prev_close = df["Open"].shift(1), df["Close"].shift(1)
    cur_open, cur_close = df["Open"], df["Close"]
    cond = (
        (prev_close > prev_open) &          # prev candle green
        (cur_close < cur_open) &            # cur candle red
        (cur_open >= prev_close) &
        (cur_close <= prev_open)
    )
    return cond.fillna(False)


def is_hammer(df: pd.DataFrame) -> pd.Series:
    body = _body(df)
    rng = _range(df)
    lower_wick = df[["Open", "Close"]].min(axis=1) - df["Low"]
    upper_wick = df["High"] - df[["Open", "Close"]].max(axis=1)
    cond = (
        (body / rng < 0.35) &
        (lower_wick > 2 * body) &
        (upper_wick < body)
    )
    return cond.fillna(False)


def is_doji(df: pd.DataFrame) -> pd.Series:
    body = _body(df)
    rng = _range(df)
    return (body / rng < 0.1).fillna(False)


def swing_highs_lows(df: pd.DataFrame, lookback: int = 5):
    """
    Simple swing high/low detector: a bar is a swing high if its High is
    the max within +/- lookback bars (and similarly for swing low).
    Used to derive naive support/resistance levels.
    """
    highs = df["High"]
    lows = df["Low"]
    is_swing_high = highs == highs.rolling(2 * lookback + 1, center=True).max()
    is_swing_low = lows == lows.rolling(2 * lookback + 1, center=True).min()
    return is_swing_high.fillna(False), is_swing_low.fillna(False)


def nearest_resistance(df: pd.DataFrame, lookback: int = 5, window: int = 100):
    """Most recent swing-high level above/near current price, using the last `window` bars."""
    is_high, _ = swing_highs_lows(df, lookback)
    recent = df.iloc[-window:]
    recent_high_mask = is_high.iloc[-window:]
    levels = recent.loc[recent_high_mask, "High"]
    return levels


def nearest_support(df: pd.DataFrame, lookback: int = 5, window: int = 100):
    """Most recent swing-low levels, using the last `window` bars."""
    _, is_low = swing_highs_lows(df, lookback)
    recent = df.iloc[-window:]
    recent_low_mask = is_low.iloc[-window:]
    levels = recent.loc[recent_low_mask, "Low"]
    return levels


def breakout_flag(df: pd.DataFrame, window: int = 20, vol_mult: float = 1.5) -> pd.Series:
    """
    True on bars where Close breaks above the highest High of the prior
    `window` bars, on volume at least `vol_mult`x the 20-day average.
    Classic momentum/breakout swing-trade setup.
    """
    prior_high = df["High"].shift(1).rolling(window).max()
    vol_avg = df["Volume"].rolling(20).mean()
    cond = (df["Close"] > prior_high) & (df["Volume"] > vol_mult * vol_avg)
    return cond.fillna(False)


def breakdown_flag(df: pd.DataFrame, window: int = 20, vol_mult: float = 1.5) -> pd.Series:
    """Mirror of breakout_flag for downside breaks (useful for exits / avoiding longs)."""
    prior_low = df["Low"].shift(1).rolling(window).min()
    vol_avg = df["Volume"].rolling(20).mean()
    cond = (df["Close"] < prior_low) & (df["Volume"] > vol_mult * vol_avg)
    return cond.fillna(False)


def add_all_patterns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["BullishEngulfing"] = is_bullish_engulfing(out)
    out["BearishEngulfing"] = is_bearish_engulfing(out)
    out["Hammer"] = is_hammer(out)
    out["Doji"] = is_doji(out)
    out["Breakout20"] = breakout_flag(out, 20)
    out["Breakdown20"] = breakdown_flag(out, 20)
    return out
