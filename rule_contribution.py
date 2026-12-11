"""
Per-rule contribution report for the frozen discovered-rule portfolio.

Uses the EXACT same portfolio backtester as the main rule backtest.
It does not change, filter, or retrain any rules.

Run:
    python rule_contribution.py --period 5y --rules rules.pkl
"""

import argparse
import pickle

import pandas as pd

from watchlist import MY_WATCHLIST
from data_fetcher import fetch_many
from dataset import build_dataset
from rule_portfolio_backtester import backtest_discovered_rules


def main():
    parser = argparse.ArgumentParser(
        description="Analyze contribution of each discovered rule."
    )
    parser.add_argument("--tickers", nargs="*", default=MY_WATCHLIST)
    parser.add_argument("--period", default="5y")
    parser.add_argument("--rules", default="rules.pkl")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--up-threshold", dest="up_threshold", type=float, default=3.0)
    parser.add_argument("--down-threshold", dest="down_threshold", type=float, default=-3.0)
    parser.add_argument("--train-frac", dest="train_frac", type=float, default=0.7)
    parser.add_argument("--max-hold", dest="max_hold", type=int, default=10)
    parser.add_argument("--cost-pct", dest="cost_pct", type=float, default=0.001)
    parser.add_argument("--initial-capital", dest="initial_capital", type=float, default=100000.0)
    parser.add_argument("--max-positions", dest="max_positions", type=int, default=10)

    args = parser.parse_args()

    print(f"Fetching {len(args.tickers)} tickers ({args.period} of daily history)...")
    raw = fetch_many(args.tickers, period=args.period, interval="1d")
    print(f"  -> got data for {len(raw)}/{len(args.tickers)} tickers")

    with open(args.rules, "rb") as f:
        rules = pickle.load(f)

    _, test_df = build_dataset(
        raw,
        horizon=args.horizon,
        up_threshold_pct=args.up_threshold,
        down_threshold_pct=args.down_threshold,
        train_frac=args.train_frac,
    )

    result = backtest_discovered_rules(
        raw_data=raw,
        rules=rules,
        test_df=test_df,
        max_hold=args.max_hold,
        cost_pct=args.cost_pct,
        initial_capital=args.initial_capital,
        max_positions=args.max_positions,
    )

    trades = result["trades"].copy()
    metrics = result["metrics"]

    print("\n" + "=" * 105)
    print("DISCOVERED-RULE CONTRIBUTION")
    print("=" * 105)
    print(f"Portfolio total return: {metrics.get('total_return_pct'):.2f}%")
    print(f"Total trades:           {metrics.get('num_trades')}")
    print(f"Cost per trade:         {args.cost_pct * 100:.2f}%")
    print("=" * 105)

    if trades.empty:
        print("No trades.")
        return

    allocation = args.initial_capital / args.max_positions

    # Each trade uses the same fixed allocation in the portfolio backtester.
    trades["pnl"] = allocation * trades["return_pct"].astype(float) / 100.0

    grouped = []
    for rule, g in trades.groupby("rule", sort=False):
        returns = g["return_pct"].astype(float)
        wins = returns[returns > 0]
        losses = returns[returns <= 0]

        gross_profit = float(wins.sum())
        gross_loss = abs(float(losses.sum()))

        grouped.append({
            "rule": rule,
            "trades": len(g),
            "win_rate_pct": len(wins) / len(g) * 100,
            "avg_trade_pct": returns.mean(),
            "pnl": g["pnl"].sum(),
            "profit_factor": (
                gross_profit / gross_loss
                if gross_loss > 0 else float("inf")
            ),
        })

    report = pd.DataFrame(grouped)

    total_pnl = float(trades["pnl"].sum())
    if total_pnl != 0:
        report["net_pnl_share_pct"] = report["pnl"] / total_pnl * 100
    else:
        report["net_pnl_share_pct"] = 0.0

    # Strongest contributors first, but keep all rules visible.
    report = report.sort_values("pnl", ascending=False).reset_index(drop=True)

    print(
        f"{'Rank':>4} {'Trades':>7} {'Win%':>8} {'Avg%':>9} "
        f"{'P&L ₹':>12} {'Net P&L share':>14} {'PF':>8}  Rule"
    )
    print("-" * 105)

    for i, row in report.iterrows():
        pf = (
            "inf"
            if row["profit_factor"] == float("inf")
            else f"{row['profit_factor']:.3f}"
        )

        print(
            f"{i + 1:>4} "
            f"{int(row['trades']):>7} "
            f"{row['win_rate_pct']:>7.1f}% "
            f"{row['avg_trade_pct']:>8.2f}% "
            f"{row['pnl']:>12,.2f} "
            f"{row['net_pnl_share_pct']:>13.1f}% "
            f"{pf:>8}  "
            f"{row['rule']}"
        )

    print("-" * 105)
    print(f"Total trade P&L: ₹{total_pnl:,.2f}")
    print(
        "\nNote: 'Net P&L share' can exceed 100% when losing rules offset "
        "profitable rules. It is not a portfolio allocation percentage."
    )


if __name__ == "__main__":
    main()
