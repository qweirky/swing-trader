"""
Verify discovered-rule count and run leave-one-rule-out analysis.

Uses the exact same portfolio backtester and test period.
This is diagnostic only: it does not modify rules.pkl.

Run:
    python rule_leave_one_out.py --period 5y --rules rules.pkl
"""

import argparse
import pickle

import pandas as pd

from watchlist import MY_WATCHLIST
from data_fetcher import fetch_many
from dataset import build_dataset
from rule_portfolio_backtester import backtest_discovered_rules


def rule_text(row):
    if isinstance(row, dict):
        return str(row.get("conditions", row.get("rule", row)))
    return str(row.get("conditions", row))


def rows_from_rules(rules):
    """Return rule rows while preserving the DataFrame structure expected by the backtester."""
    if isinstance(rules, pd.DataFrame):
        return [rules.iloc[i] for i in range(len(rules))]
    if isinstance(rules, list):
        return rules
    raise TypeError(
        f"Unsupported rules.pkl type: {type(rules).__name__}. "
        "Expected a pandas DataFrame or list."
    )


def remove_rule(rules, index):
    """Remove one rule while keeping the same container type."""
    if isinstance(rules, pd.DataFrame):
        return rules.drop(rules.index[index]).reset_index(drop=True)
    return [r for i, r in enumerate(rules) if i != index]


def main():
    parser = argparse.ArgumentParser()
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

    with open(args.rules, "rb") as f:
        rules = pickle.load(f)

    rule_rows = rows_from_rules(rules)

    print(f"Rules stored in {args.rules}: {len(rule_rows)}")
    print(f"rules.pkl type: {type(rules).__name__}")

    print(f"Fetching {len(args.tickers)} tickers ({args.period} of daily history)...")
    raw = fetch_many(args.tickers, period=args.period, interval="1d")
    print(f"  -> got data for {len(raw)}/{len(args.tickers)} tickers")

    _, test_df = build_dataset(
        raw,
        horizon=args.horizon,
        up_threshold_pct=args.up_threshold,
        down_threshold_pct=args.down_threshold,
        train_frac=args.train_frac,
    )

    baseline = backtest_discovered_rules(
        raw_data=raw,
        rules=rules,
        test_df=test_df,
        max_hold=args.max_hold,
        cost_pct=args.cost_pct,
        initial_capital=args.initial_capital,
        max_positions=args.max_positions,
    )

    baseline_trades = baseline["trades"]
    baseline_return = baseline["metrics"].get("total_return_pct", 0.0)

    # The contribution table showed rule strings because the backtester stores
    # the conditions string in the trade's "rule" column.
    used_text = set()
    if not baseline_trades.empty and "rule" in baseline_trades.columns:
        used_text = set(baseline_trades["rule"].astype(str))

    rule_texts = [rule_text(r) for r in rule_rows]
    used_count = sum(t in used_text for t in rule_texts)

    print("\n" + "=" * 100)
    print("RULE COUNT / TEST USAGE")
    print("=" * 100)
    print(f"Stored rules:        {len(rule_rows)}")
    print(f"Rules with trades:   {used_count}")
    print(f"Rules with no trades:{len(rule_rows) - used_count}")

    no_trade = [
        (i + 1, text)
        for i, text in enumerate(rule_texts)
        if text not in used_text
    ]

    if no_trade:
        print("\nRules with zero final-test trades:")
        for idx, text in no_trade:
            print(f"  Rule {idx}: {text}")

    print("\n" + "=" * 100)
    print("LEAVE-ONE-RULE-OUT")
    print("=" * 100)
    print("Each row removes one stored rule, then reruns the same portfolio backtest.")
    print("Positive delta means the portfolio return increased when that rule was removed.")
    print()

    print(
        f"{'Rule':>5} {'Trades':>7} {'Return':>10} "
        f"{'Delta vs all':>14} {'Sharpe':>9} {'PF':>8}  Rule"
    )
    print("-" * 120)

    rows = []

    for i, text in enumerate(rule_texts):
        reduced_rules = remove_rule(rules, i)

        result = backtest_discovered_rules(
            raw_data=raw,
            rules=reduced_rules,
            test_df=test_df,
            max_hold=args.max_hold,
            cost_pct=args.cost_pct,
            initial_capital=args.initial_capital,
            max_positions=args.max_positions,
        )

        m = result["metrics"]
        ret = m.get("total_return_pct", 0.0)
        delta = ret - baseline_return

        rows.append((
            i + 1,
            len(result["trades"]),
            ret,
            delta,
            m.get("sharpe_ratio", 0.0),
            m.get("profit_factor", 0.0),
            text,
        ))

    rows.sort(key=lambda x: x[3], reverse=True)

    for rank, trades, ret, delta, sharpe, pf, text in rows:
        pf_text = f"{pf:.3f}" if pf != float("inf") else "inf"
        print(
            f"{rank:>5} "
            f"{trades:>7} "
            f"{ret:>9.2f}% "
            f"{delta:>13.2f}% "
            f"{sharpe:>9.3f} "
            f"{pf_text:>8}  "
            f"{text}"
        )

    print("-" * 120)
    print(f"All rules baseline: {baseline_return:.2f}%")
    print(
        "\nInterpretation: positive Delta = removing that rule improved the "
        "final-test result; negative Delta = removing it reduced the result."
    )


if __name__ == "__main__":
    main()
