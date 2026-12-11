"""
Build a pooled, labeled feature dataset across many stocks.

The split remains time-based, per ticker, exactly as before.
The important addition is a volatility-normalized target:

    forward_return_atr = forward_return_pct / atr_pct

This asks:
    "How large was the future swing relative to the stock's current
     daily ATR?"

For example:
    +6% forward return with ATR=2%  -> +3.0 ATR
    +6% forward return with ATR=5%  -> +1.2 ATR

This makes the ML target more comparable across stocks with different
volatility.
"""

import numpy as np
import pandas as pd

from prepare import prepare
from feature_engineering import build_features, get_feature_columns
from labeling import build_labels


def build_dataset(
    raw_data: dict,
    horizon: int = 10,
    up_threshold_pct: float = 3.0,
    down_threshold_pct: float = -3.0,
    train_frac: float = 0.7,
    min_rows: int = 80,
):
    """
    Returns (train_df, test_df).

    Each row is one (ticker, date) with:
      - engineered features
      - forward_return_pct
      - label
      - forward_return_atr

    forward_return_atr is calculated only from the already-known
    entry-day ATR feature and the future return target. It is therefore
    safe for supervised learning.
    """

    train_frames = []
    test_frames = []

    for ticker, raw_df in raw_data.items():

        if len(raw_df) < min_rows:
            continue

        prepped = prepare(raw_df)
        feats = build_features(prepped)

        labels = build_labels(
            prepped,
            horizon,
            up_threshold_pct,
            down_threshold_pct,
        )

        combined = feats.join(labels)

        combined["ticker"] = ticker
        combined["Close"] = prepped["Close"]

        # Need a known future return.
        combined = combined.dropna(
            subset=["forward_return_pct"]
        )

        if len(combined) < min_rows:
            continue

        # Volatility-normalized 10-day forward return.
        # ATR% is an entry-time feature, so this does not introduce
        # lookahead.
        combined["forward_return_atr"] = (
            combined["forward_return_pct"]
            / combined["atr_pct"].replace(0, np.nan)
        )

        combined = combined.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        combined = combined.dropna(
            subset=["forward_return_atr"]
        )

        if len(combined) < min_rows:
            continue

        split_idx = int(
            len(combined) * train_frac
        )

        train_frames.append(
            combined.iloc[:split_idx]
        )

        test_frames.append(
            combined.iloc[split_idx:]
        )

    train_df = (
        pd.concat(train_frames)
        if train_frames
        else pd.DataFrame()
    )

    test_df = (
        pd.concat(test_frames)
        if test_frames
        else pd.DataFrame()
    )

    return train_df, test_df


def latest_feature_rows(raw_data: dict) -> pd.DataFrame:
    """
    Returns one current feature row per ticker.

    No future target is created here because future prices are unknown
    during live screening.
    """

    rows = []

    for ticker, raw_df in raw_data.items():

        if raw_df.empty:
            continue

        prepped = prepare(raw_df)
        feats = build_features(prepped)

        last = feats.iloc[[-1]].copy()

        last["ticker"] = ticker
        last["date"] = prepped.index[-1]
        last["Close"] = prepped["Close"].iloc[-1]

        rows.append(last)

    if not rows:
        return pd.DataFrame()

    out = pd.concat(rows)

    feature_cols = get_feature_columns()

    out = out.dropna(
        subset=feature_cols
    )

    return out
