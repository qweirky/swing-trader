"""
Labeling for supervised learning.

A label answers: "if I had bought at this bar's close, was it a good
swing trade?" We define "good" using a forward-looking window, which
means the label for bar t depends on prices AFTER t. This is fine and
necessary for training -- but it means the LAST `horizon` bars of any
stock's history can't be labeled (we don't yet know the outcome), and
you must NEVER use label information to compute a feature (that would
be lookahead leakage). feature_engineering.py already avoids this;
this module keeps labels in a clearly separate place so the two never
get mixed up.
"""

import pandas as pd
import numpy as np


def build_labels(df: pd.DataFrame, horizon: int = 10, up_threshold_pct: float = 3.0,
                  down_threshold_pct: float = -3.0) -> pd.DataFrame:
    """
    df: OHLCV DataFrame (raw or prepared -- only needs 'Close').
    horizon: how many bars ahead to look (e.g. 10 trading days ~ 2 weeks).
    up_threshold_pct: forward return needed to count as a "win" (label=1).
    down_threshold_pct: forward return at/below this counts as a clear
                         "loss" (label=0). Returns in between are
                         ambiguous ("meh" trades) and labeled NaN so
                         they can be excluded from training -- this
                         keeps the classifier focused on learning what
                         separates clear wins from clear losses, rather
                         than being confused by noise in the middle.

    Returns a DataFrame with:
        forward_return_pct : the actual % return over the horizon
        label               : 1 (win), 0 (loss), or NaN (ambiguous/unknown)
    """
    close = df["Close"]
    future_close = close.shift(-horizon)
    forward_return_pct = (future_close - close) / close * 100

    label = pd.Series(np.nan, index=df.index)
    label[forward_return_pct >= up_threshold_pct] = 1
    label[forward_return_pct <= down_threshold_pct] = 0

    out = pd.DataFrame({
        "forward_return_pct": forward_return_pct,
        "label": label,
    }, index=df.index)

    # Last `horizon` bars have no known future -- explicitly blank them out
    # even if a fluke NaN pattern made them look labelable above.
    out.iloc[-horizon:] = np.nan

    return out
