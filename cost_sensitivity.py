"""
Transaction-cost sensitivity for the frozen discovered-rule portfolio strategy.

Runs the SAME portfolio backtester at several per-trade cost assumptions.
No rules, features, or model settings are changed.

Run:
    python cost_sensitivity.py --period 5y --rules rules.pkl
"""

import argparse
import pickle

from watchlist import MY_WATCHLIST
from data_fetcher import fetch_many
from dataset import build_dataset
from rule_portfolio_backtester import backtest_discovered_rules


def main():
    parser = argparse.ArgumentParser(
        description="Test discovered-rule portfolio performance under different trading costs."
    )
    parser.add_argument(
        "--tickers", nargs="*", default=MY_WATCHLIST
    )
    parser.add_argument(
        "--period", default="5y"
    )
    parser.add_argument(
        "--rules", default="rules.pkl"
    )
    parser.add_argument(
        "--horizon", type=int, default=10
    )
    parser.add_argument(
        "--up-threshold", dest="up_threshold", type=float, default=3.0
    )
    parser.add_argument(
        "--down-threshold", dest="down_threshold", type=float, default=-3.0
    )
    parser.add_argument(
        "--train-frac", dest="train_frac", type=float, default=0.7
    )
    parser.add_argument(
        "--max-hold", dest="max_hold", type=int, default=10
    )
    parser.add_argument(
        "--initial-capital", dest="initial_capital", type=float, default=100000.0
    )
    parser.add_argument(
        "--max-positions", dest="max_positions", type=int, default=10
    )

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

    if test_df.empty:
        raise ValueError("Test dataset is empty.")

    costs = [0.001, 0.002, 0.003, 0.005]

    print("\n" + "=" * 78)
    print("TRANSACTION-COST SENSITIVITY")
    print("=" * 78)
    print("Same frozen rules, same test period, same position sizing.")
    print("Cost is the per-completed-trade haircut used by the backtester.\n")

    rows = []

    for cost in costs:
        result = backtest_discovered_rules(
            raw_data=raw,
            rules=rules,
            test_df=test_df,
            max_hold=args.max_hold,
            cost_pct=cost,
            initial_capital=args.initial_capital,
            max_positions=args.max_positions,
        )

        m = result["metrics"]

        rows.append({
            "cost_pct": cost * 100,
            "final_capital": m.get("final_capital"),
            "total_return_pct": m.get("total_return_pct"),
            "annualized_return_pct": m.get("annualized_return_pct"),
            "max_drawdown_pct": m.get("max_drawdown_pct"),
            "sharpe": m.get("sharpe_ratio"),
            "trades": m.get("num_trades"),
            "win_rate_pct": m.get("win_rate_pct"),
            "avg_trade_pct": m.get("avg_trade_return_pct"),
            "profit_factor": m.get("profit_factor"),
        })

    print(
        f"{'Cost':>8} {'Final ₹':>12} {'Return':>10} {'Annual':>10} "
        f"{'Drawdown':>10} {'Sharpe':>9} {'Trades':>8} {'Avg trade':>11} {'PF':>8}"
    )
    print("-" * 100)

    for r in rows:
        print(
            f"{r['cost_pct']:>7.2f}% "
            f"{r['final_capital']:>12,.2f} "
            f"{r['total_return_pct']:>9.2f}% "
            f"{r['annualized_return_pct']:>9.2f}% "
            f"{r['max_drawdown_pct']:>9.2f}% "
            f"{r['sharpe']:>9.3f} "
            f"{r['trades']:>8} "
            f"{r['avg_trade_pct']:>10.2f}% "
            f"{r['profit_factor']:>8.3f}"
        )


if __name__ == "__main__":
    main()
