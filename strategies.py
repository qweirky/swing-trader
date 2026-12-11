"""
Swing-trading strategies (holding period: a few days to a few weeks).

Each strategy is a function that takes a fully-prepared DataFrame
(OHLCV + indicators + patterns, see prepare.py) and returns a boolean
Series: True on bars where the strategy's ENTRY condition fires.

Each strategy also defines its exit rule as a separate function used
by the backtester (e.g. "exit after N bars", "exit on stop-loss/target",
"exit when RSI crosses back above 60").

Keeping entry and exit as separate, explicit functions means you can
mix and match, and it makes the backtest results honestly comparable.
"""

import pandas as pd


# ---------------------------------------------------------------------
# Strategy 1: RSI Oversold Bounce (mean reversion)
# Entry: RSI < 30 (oversold) AND price above SMA200 (still in uptrend)
# Exit: RSI crosses back above 55, or max holding period reached
# ---------------------------------------------------------------------
def rsi_oversold_bounce_entry(df: pd.DataFrame) -> pd.Series:
    cond = (df["RSI14"] < 30) & (df["Close"] > df["SMA200"])
    return cond.fillna(False)

def rsi_oversold_bounce_exit(df: pd.DataFrame, entry_idx: int, max_hold: int = 10):
    """Returns the exit index: first bar after entry where RSI > 55, or max_hold bars later."""
    rsi_series = df["RSI14"]
    end = min(entry_idx + max_hold, len(df) - 1)
    for i in range(entry_idx + 1, end + 1):
        if rsi_series.iloc[i] > 55:
            return i
    return end


# ---------------------------------------------------------------------
# Strategy 2: Volume Breakout Momentum
# Entry: price breaks 20-day high on >1.5x average volume
# Exit: fixed target/stop using ATR, or max holding period
# ---------------------------------------------------------------------
def breakout_momentum_entry(df: pd.DataFrame) -> pd.Series:
    return df["Breakout20"].fillna(False)

def breakout_momentum_exit(df: pd.DataFrame, entry_idx: int, max_hold: int = 15,
                            atr_stop_mult: float = 1.5, atr_target_mult: float = 3.0):
    """
    ATR-based stop-loss / target: exits when price hits either, or after max_hold bars.
    """
    entry_price = df["Close"].iloc[entry_idx]
    atr_val = df["ATR14"].iloc[entry_idx]
    if pd.isna(atr_val) or atr_val == 0:
        return min(entry_idx + max_hold, len(df) - 1)
    stop = entry_price - atr_stop_mult * atr_val
    target = entry_price + atr_target_mult * atr_val
    end = min(entry_idx + max_hold, len(df) - 1)
    for i in range(entry_idx + 1, end + 1):
        low, high = df["Low"].iloc[i], df["High"].iloc[i]
        if low <= stop:
            return i
        if high >= target:
            return i
    return end


# ---------------------------------------------------------------------
# Strategy 3: Golden Cross Trend Following
# Entry: SMA20 crosses above SMA50 (short-term uptrend confirmed),
#        with MACD histogram positive (momentum agrees)
# Exit: SMA20 crosses back below SMA50, or max holding period
# ---------------------------------------------------------------------
def golden_cross_entry(df: pd.DataFrame) -> pd.Series:
    cross_up = (df["SMA20"] > df["SMA50"]) & (df["SMA20"].shift(1) <= df["SMA50"].shift(1))
    cond = cross_up & (df["MACD_Hist"] > 0)
    return cond.fillna(False)

def golden_cross_exit(df: pd.DataFrame, entry_idx: int, max_hold: int = 20):
    end = min(entry_idx + max_hold, len(df) - 1)
    for i in range(entry_idx + 1, end + 1):
        if df["SMA20"].iloc[i] < df["SMA50"].iloc[i]:
            return i
    return end


# ---------------------------------------------------------------------
# Strategy 4: Bullish Reversal at Support (price action)
# Entry: hammer or bullish engulfing candle forms near a recent swing-low
#        support level, with RSI < 45 (not overbought)
# Exit: fixed max holding period with ATR stop/target
# ---------------------------------------------------------------------
def support_reversal_entry(df: pd.DataFrame, support_tolerance_pct: float = 0.02) -> pd.Series:
    from patterns import nearest_support
    cond = pd.Series(False, index=df.index)
    pattern_hit = (df["Hammer"] | df["BullishEngulfing"]) & (df["RSI14"] < 45)
    hit_indices = df.index[pattern_hit.fillna(False)]
    for idx in hit_indices:
        i = df.index.get_loc(idx)
        window_df = df.iloc[max(0, i - 100):i]
        supports = nearest_support(window_df)
        if supports.empty:
            continue
        price = df["Close"].iloc[i]
        near = (abs(supports - price) / price <= support_tolerance_pct).any()
        if near:
            cond.iloc[i] = True
    return cond

def support_reversal_exit(df: pd.DataFrame, entry_idx: int, max_hold: int = 12,
                           atr_stop_mult: float = 1.2, atr_target_mult: float = 2.5):
    return breakout_momentum_exit(df, entry_idx, max_hold, atr_stop_mult, atr_target_mult)


# ---------------------------------------------------------------------
# Registry: name -> (entry_fn, exit_fn, description)
# ---------------------------------------------------------------------
STRATEGIES = {
    "rsi_oversold_bounce": {
        "entry": rsi_oversold_bounce_entry,
        "exit": rsi_oversold_bounce_exit,
        "description": "Buy oversold dips (RSI<30) within an uptrend (price>SMA200); "
                        "exit when RSI recovers past 55.",
    },
    "breakout_momentum": {
        "entry": breakout_momentum_entry,
        "exit": breakout_momentum_exit,
        "description": "Buy 20-day high breakouts on strong volume (>1.5x avg); "
                        "ATR-based stop/target.",
    },
    "golden_cross": {
        "entry": golden_cross_entry,
        "exit": golden_cross_exit,
        "description": "Buy when SMA20 crosses above SMA50 with positive MACD momentum; "
                        "exit on the reverse cross.",
    },
    "support_reversal": {
        "entry": support_reversal_entry,
        "exit": support_reversal_exit,
        "description": "Buy hammer/bullish-engulfing candles forming near recent swing-low "
                        "support, RSI<45; ATR-based stop/target.",
    },
}
