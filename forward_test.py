"""
Live/forward paper-trading signal check for the frozen discovered-rule strategy.

Unlike the historical dataset builder, this script does NOT require future
10-day returns. It calculates features from the latest available OHLCV data
and applies the frozen rules to the latest completed daily bar.

No real orders are placed and rules.pkl is not modified.

Run:
    python forward_test.py
"""

import argparse
import pickle
import pandas as pd

from watchlist import MY_WATCHLIST
from data_fetcher import fetch_many
from prepare import prepare
from feature_engineering import build_features


def _rule_matches(row, conditions):
    for cond in conditions:
        feature = cond["feature"]
        op = cond["op"]
        threshold = cond["threshold"]

        if feature not in row.index:
            return False

        value = row[feature]

        if pd.isna(value):
            return False

        if op == "<":
            ok = value < threshold
        elif op == "<=":
            ok = value <= threshold
        elif op == ">":
            ok = value > threshold
        elif op == ">=":
            ok = value >= threshold
        elif op in ("==", "==1"):
            ok = value == threshold
        elif op in ("!=", "!=1"):
            ok = value != threshold
        else:
            raise ValueError(f"Unsupported rule operator: {op}")

        if not ok:
            return False

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=MY_WATCHLIST)
    parser.add_argument("--period", default="1y")
    parser.add_argument("--rules", default="rules.pkl")
    parser.add_argument("--max-positions", type=int, default=10)
    args = parser.parse_args()

    print(f"Fetching {len(args.tickers)} tickers ({args.period} of daily history)...")
    raw = fetch_many(args.tickers, period=args.period, interval="1d")
    print(f"  -> got data for {len(raw)}/{len(args.tickers)} tickers")

    with open(args.rules, "rb") as f:
        rules = pickle.load(f)

    if not isinstance(rules, pd.DataFrame):
        raise TypeError(
            f"rules.pkl contains {type(rules).__name__}; expected pandas DataFrame."
        )

    print(f"Loaded {len(rules)} frozen rules.")

    signals = []

    for ticker, df in raw.items():
        if df is None or df.empty:
            continue

        prepped = prepare(df.copy())
        feat = build_features(prepped)
        if feat.empty:
            continue

        latest = feat.iloc[-1]
        latest_date = feat.index[-1]

        matched = []

        for _, rule_row in rules.iterrows():
            conditions = rule_row["conditions"]

            if isinstance(conditions, str):
                # Rules.pkl should contain a Python list of condition dicts.
                conditions = eval(conditions, {"__builtins__": {}}, {"nan": float("nan")})

            if _rule_matches(latest, conditions):
                matched.append({
                    "ticker": ticker,
                    "date": latest_date,
                    "rule_score": float(rule_row.get("rule_score", 0.0)),
                    "rule": rule_row.get("rule", rule_row.get("conditions", "")),
                })

        signals.extend(matched)

    print("\n" + "=" * 100)
    print("LIVE / FORWARD PAPER-TRADING SIGNALS")
    print("=" * 100)

    if not signals:
        print("No rules triggered on the latest available daily bars.")
        return

    signal_df = pd.DataFrame(signals)
    signal_df = signal_df.sort_values(
        ["rule_score", "ticker"], ascending=[False, True]
    )

    # Multiple rules can trigger for one ticker. Keep the highest-scoring one.
    signal_df = signal_df.drop_duplicates("ticker", keep="first")

    latest_date = signal_df["date"].max()

    print(f"Latest available bar: {latest_date}")
    print(f"Tickers with at least one matching rule: {len(signal_df)}")
    print(f"Maximum paper positions: {args.max_positions}")
    print("\nThese are PAPER signals only. No orders are placed.")
    print("Intended entry: next trading day's OPEN.\n")

    display = signal_df.head(args.max_positions).copy()
    pd.set_option("display.max_colwidth", 140)
    pd.set_option("display.width", 220)

    print(display.to_string(index=False))

    if len(signal_df) > args.max_positions:
        print(
            f"\n{len(signal_df) - args.max_positions} additional matching "
            "tickers were not selected because max_positions was reached."
        )


if __name__ == "__main__":
    main()
