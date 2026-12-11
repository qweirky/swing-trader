"""
Concise report for the discovered-rule portfolio backtest.

Run from the project folder:
    python portfolio_report.py --period 5y --rules rules.pkl

Reports:
- overall portfolio metrics
- calendar-year portfolio returns
- NIFTY 50 buy-and-hold returns over the same test period
- yearly NIFTY returns
"""

import argparse
import pickle
import pandas as pd

from main import load_universe
from dataset import build_dataset
from rule_portfolio_backtester import backtest_discovered_rules
from data_fetcher import fetch_many
from prepare import prepare


def annual_returns_from_equity(equity_df):
    if equity_df.empty:
        return pd.Series(dtype=float)

    eq = equity_df.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.sort_values("date").set_index("date")["equity"]

    # Use the equity immediately available at the first and last
    # observation of each calendar year. The first year may be partial.
    yearly = []
    prev_end = None
    for year, group in eq.groupby(eq.index.year):
        start_value = float(group.iloc[0]) if prev_end is None else float(prev_end)
        end_value = float(group.iloc[-1])
        ret = (end_value / start_value - 1.0) * 100.0
        yearly.append({"year": year, "return_pct": ret})
        prev_end = end_value

    return pd.DataFrame(yearly)


def benchmark_returns(index_df, start_date, end_date):
    if index_df.empty:
        return None, None

    df = prepare(index_df)
    close = df["Close"].dropna().astype(float)
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()
    close = close.loc[(close.index >= start_date) & (close.index <= end_date)]

    if len(close) < 2:
        return None, None

    total = (close.iloc[-1] / close.iloc[0] - 1.0) * 100.0

    rows = []
    prev_end = None
    for year, group in close.groupby(close.index.year):
        start_value = float(group.iloc[0]) if prev_end is None else float(prev_end)
        end_value = float(group.iloc[-1])
        rows.append({
            "year": year,
            "return_pct": (end_value / start_value - 1.0) * 100.0,
        })
        prev_end = end_value

    return total, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", default="5y")
    parser.add_argument("--rules", default="rules.pkl")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--up-threshold", type=float, default=3.0)
    parser.add_argument("--down-threshold", type=float, default=-3.0)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--max-hold", type=int, default=10)
    parser.add_argument("--cost-pct", type=float, default=0.001)
    parser.add_argument("--initial-capital", type=float, default=100000.0)
    parser.add_argument("--max-positions", type=int, default=10)
    args = parser.parse_args()

    from watchlist import MY_WATCHLIST

    raw = load_universe(MY_WATCHLIST, period=args.period)
    train_df, test_df = build_dataset(
        raw,
        horizon=args.horizon,
        up_threshold_pct=args.up_threshold,
        down_threshold_pct=args.down_threshold,
        train_frac=args.train_frac,
    )

    with open(args.rules, "rb") as f:
        rules = pickle.load(f)
    if not isinstance(rules, pd.DataFrame):
        rules = pd.DataFrame(rules)

    result = backtest_discovered_rules(
        raw,
        rules,
        test_df,
        max_hold=args.max_hold,
        cost_pct=args.cost_pct,
        initial_capital=args.initial_capital,
        max_positions=args.max_positions,
    )

    metrics = result["metrics"]
    equity = result["equity_curve"]

    print("\n" + "=" * 70)
    print("DISCOVERED-RULE PORTFOLIO REPORT")
    print("=" * 70)
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    yearly = annual_returns_from_equity(equity)
    print("\n" + "=" * 70)
    print("PORTFOLIO YEAR-BY-YEAR")
    print("=" * 70)
    if yearly.empty:
        print("No yearly data.")
    else:
        for _, row in yearly.iterrows():
            print(f"  {int(row['year'])}: {row['return_pct']:+.2f}%")

    if not equity.empty:
        start_date = pd.to_datetime(equity["date"]).min()
        end_date = pd.to_datetime(equity["date"]).max()
        print(f"\nBenchmark period: {start_date.date()} -> {end_date.date()}")

        try:
            nifty_raw = fetch_many(["^NSEI"], period=args.period, interval="1d")
            nifty = nifty_raw.get("^NSEI")
            total, nifty_yearly = benchmark_returns(nifty, start_date, end_date)

            print("\n" + "=" * 70)
            print("NIFTY 50 BUY-AND-HOLD")
            print("=" * 70)
            if total is None:
                print("  Could not calculate NIFTY benchmark.")
            else:
                print(f"  Same-period return: {total:+.2f}%")
                if nifty_yearly is not None:
                    for _, row in nifty_yearly.iterrows():
                        print(f"  {int(row['year'])}: {row['return_pct']:+.2f}%")
        except Exception as exc:
            print(f"\nCould not fetch NIFTY benchmark: {exc}")


if __name__ == "__main__":
    main()
