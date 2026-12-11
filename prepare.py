"""
Prepares a raw OHLCV DataFrame by attaching all indicators + patterns,
so strategies can be evaluated on it.
"""

import pandas as pd
from indicators import add_all_indicators
from patterns import add_all_patterns


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = add_all_indicators(df)
    out = add_all_patterns(out)
    return out
