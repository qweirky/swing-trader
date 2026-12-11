"""
Main CLI.

Original commands (hand-written strategies):
    python main.py backtest --strategy all
    python main.py screen --strategy all

New commands (ML + rule discovery):
    python main.py discover                 # find new rule-based strategies via search
    python main.py train-ml                 # train the ML model, save it to disk
    python main.py screen-hybrid            # screen using ML + discovered rules together

Typical first-time workflow for the ML/rule side:
    python main.py discover --save-rules rules.pkl
    python main.py train-ml
    python main.py screen-hybrid --rules rules.pkl

Run `python main.py <command> --help` for all options on any command.
"""

import argparse
import pickle
import pandas as pd
from tabulate import tabulate

from watchlist import MY_WATCHLIST
from data_fetcher import fetch_many
from prepare import prepare
from strategies import STRATEGIES
from backtester import backtest_universe
from screener import screen_universe

from dataset import build_dataset, latest_feature_rows
from feature_engineering import get_feature_columns
from rule_search import search as rule_search_fn
from ml_model import train_model, return_threshold_table, save_model, load_model, predict_latest
from hybrid import combined_screen, top_ml_features
from rule_portfolio_backtester import backtest_discovered_rules


def load_universe(tickers, period="2y"):
    print(f"Fetching {len(tickers)} tickers ({period} of daily history)...")
    raw = fetch_many(tickers, period=period, interval="1d")
    print(f"  -> got data for {len(raw)}/{len(tickers)} tickers")
    return raw


# ------------------------- original commands -------------------------

def cmd_backtest(args):
    raw = load_universe(args.tickers, period=args.period)
    data = {t: prepare(df) for t, df in raw.items()}
    names = list(STRATEGIES.keys()) if args.strategy == "all" else [args.strategy]

    for name in names:
        print(f"\n{'=' * 70}\nSTRATEGY: {name}\n{STRATEGIES[name]['description']}\n{'=' * 70}")
        summary = backtest_universe(data, name, max_hold=args.max_hold, cost_pct=args.cost_pct)
        if summary.empty:
            print("No trades generated for this strategy across the universe.")
            continue
        print(tabulate(summary, headers="keys", tablefmt="simple", showindex=False))
        traded = summary[summary["num_trades"] > 0]
        if not traded.empty:
            print(f"\n  Universe average win rate: {traded['win_rate'].mean():.1f}%  "
                  f"| avg return/trade: {traded['avg_return_pct'].mean():.2f}%  "
                  f"| total stocks with trades: {len(traded)}/{len(summary)}")


def cmd_screen(args):
    raw = load_universe(args.tickers, period=args.period)
    data = {t: prepare(df) for t, df in raw.items()}
    names = None if args.strategy == "all" else [args.strategy]
    result = screen_universe(data, strategy_names=names, lookback_bars=args.lookback_bars)

    print(f"\n{'=' * 70}\nSCREENER RESULTS ({'all strategies' if names is None else args.strategy})\n{'=' * 70}")
    if result.empty:
        print("No stocks currently satisfy the selected strategy/strategies.")
    else:
        print(tabulate(result, headers="keys", tablefmt="simple", showindex=False))
        print(f"\n{len(result)} signal(s) found across {result['ticker'].nunique()} stock(s).")


# ------------------------- ML / rule-discovery commands -------------------------

def cmd_discover(args):
    raw = load_universe(args.tickers, period=args.period)
    train_df, test_df = build_dataset(
        raw, horizon=args.horizon, up_threshold_pct=args.up_threshold,
        down_threshold_pct=args.down_threshold, train_frac=args.train_frac,
    )
    print(f"Train rows: {len(train_df)}  |  Test rows: {len(test_df)}")
    if train_df.empty or test_df.empty:
        print("Not enough data to search. Try more tickers or a longer --period.")
        return

    feature_cols = get_feature_columns()
    print(f"Searching up to {args.n_candidates} candidate rules "
          f"(1-{args.max_conditions} conditions each)...")
    results = rule_search_fn(
        train_df, test_df, feature_cols,
        max_conditions=args.max_conditions, n_candidates=args.n_candidates,
        min_train_trades=args.min_train_trades, min_test_trades=args.min_test_trades,
        up_threshold_pct=args.up_threshold, top_k=args.top_k,
    )

    print(f"\n{'=' * 70}\nTOP {len(results)} DISCOVERED RULES (selected using validation, then evaluated on final test set)\n{'=' * 70}")
    if results.empty:
        print("No rules survived the train->test check. Try lowering --min-test-trades, "
              "raising --n-candidates, or using a larger/longer watchlist.")
        return

    display_cols = [
        "rule",
        "train_trades",
        "train_win_rate",
        "validation_trades",
        "validation_win_rate",
        "validation_avg_return_pct",
        "test_trades",
        "test_win_rate",
        "test_avg_return_pct",
        "win_rate_drop",
    ]
    print(tabulate(results[display_cols], headers="keys", tablefmt="simple", showindex=True))
    print("\nNote: 'win_rate_drop' = train win rate minus test win rate. A large positive "
          "drop means the rule looked better on train than it held up on unseen test data "
          "-- treat those with more caution even if still in the top list.")

    if args.save_rules:
        with open(args.save_rules, "wb") as f:
            pickle.dump(results, f)
        print(f"\nSaved discovered rules to {args.save_rules}")


def cmd_train_ml(args):
    raw = load_universe(args.tickers, period=args.period)
    train_df, test_df = build_dataset(
        raw, horizon=args.horizon, up_threshold_pct=args.up_threshold,
        down_threshold_pct=args.down_threshold, train_frac=args.train_frac,
    )
    if train_df.empty or test_df.empty:
        print("Not enough data to train. Try more tickers or a longer --period.")
        return

    feature_cols = get_feature_columns()
    print(f"Training Random Forest return model on {len(train_df)} rows, testing on {len(test_df)} rows...")
    bundle = train_model(train_df, test_df, feature_cols,
                          n_estimators=args.n_estimators, max_depth=args.max_depth)

    print(f"\n{'=' * 70}\nMODEL PERFORMANCE (out-of-sample test set)\n{'=' * 70}")
    for k, v in bundle["metrics"].items():
        print(f"  {k}: {v}")

    print(f"\nTop 10 most important features (what the model actually leans on):")
    print(tabulate(bundle["feature_importances"].head(10), headers="keys",
                    tablefmt="simple", showindex=False))

    print(f"\nWin rate vs confidence threshold (higher threshold = fewer, more confident signals):")
    print(tabulate(return_threshold_table(test_df, feature_cols, bundle["model"]),
                    headers="keys", tablefmt="simple", showindex=False))

    save_model(bundle, args.model_path)
    print(f"\nModel saved to {args.model_path}")


def cmd_screen_hybrid(args):
    raw = load_universe(args.tickers, period=args.period)
    latest = latest_feature_rows(raw)
    if latest.empty:
        print("No stocks have enough history to compute current features.")
        return

    try:
        bundle = load_model(args.model_path)
    except FileNotFoundError:
        print(f"No trained model found at {args.model_path}. Run `train-ml` first.")
        return

    top_rules = None
    if args.rules:
        try:
            with open(args.rules, "rb") as f:
                top_rules = pickle.load(f)
        except FileNotFoundError:
            print(f"No rules file found at {args.rules}. Run `discover --save-rules {args.rules}` first. "
                  f"Continuing with ML-only screening.")

    result = combined_screen(latest, bundle, top_rules, ml_threshold=args.ml_threshold)

    print(f"\n{'=' * 70}\nHYBRID SCREEN RESULTS\n{'=' * 70}")
    display_cols = [
        "ticker",
        "date",
        "Close",
        "ml_expected_return_pct",
        "ml_flag",
        "rules_matched_count",
        "matched_rules",
        "consensus",
    ]
    print(tabulate(result[display_cols], headers="keys", tablefmt="simple", showindex=False))

    consensus = result[result["consensus"]]
    print(
        f"\n{len(consensus)} stock(s) where the ML model predicts at least "
        f"{args.ml_threshold:.1f}% forward return AND at least one discovered "
        f"rule agrees."
    )
def cmd_backtest_rules(args):
    raw = load_universe(args.tickers, period=args.period)

    train_df, test_df = build_dataset(
        raw,
        horizon=args.horizon,
        up_threshold_pct=args.up_threshold,
        down_threshold_pct=args.down_threshold,
        train_frac=args.train_frac,
    )

    if train_df.empty or test_df.empty:
        print("Not enough data to run the rule portfolio backtest.")
        return

    try:
        with open(args.rules, "rb") as f:
            rules = pickle.load(f)
    except FileNotFoundError:
        print(
            f"No rules file found at {args.rules}. "
            f"Run discover --save-rules {args.rules} first."
        )
        return

    result = backtest_discovered_rules(
        raw_data=raw,
        rules=rules,
        test_df=test_df,
        max_hold=args.max_hold,
        cost_pct=args.cost_pct,
        initial_capital=args.initial_capital,
        max_positions=args.max_positions,
    )

    metrics = result["metrics"]

    print(
        f"\n{'=' * 70}\n"
        f"DISCOVERED-RULE PORTFOLIO BACKTEST\n"
        f"{'=' * 70}"
    )

    if not metrics:
        print("No rule signals occurred during the final test period.")
        return

    for key, value in metrics.items():
        print(f"  {key}: {value}")

    trades = result["trades"]

    if not trades.empty:
        print(
            f"\n{'=' * 70}\n"
            f"TRADE SUMMARY\n"
            f"{'=' * 70}"
        )

        print(
            tabulate(
                trades,
                headers="keys",
                tablefmt="simple",
                showindex=False,
            )
        )

def main():
    parser = argparse.ArgumentParser(description="NSE Swing Trading Strategy Screener & Backtester")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tickers", nargs="*", default=MY_WATCHLIST,
                         help="List of NSE tickers. Defaults to built-in watchlist.")
    common.add_argument("--period", default="2y", help="History window, e.g. 1y, 2y, 5y (default: 2y)")

    # --- backtest (hand-written strategies) ---
    bt = sub.add_parser("backtest", parents=[common], help="Backtest hand-written strategies over history")
    bt.add_argument("--strategy", default="all", choices=list(STRATEGIES.keys()) + ["all"])
    bt.add_argument("--max-hold", dest="max_hold", type=int, default=15)
    bt.add_argument("--cost-pct", dest="cost_pct", type=float, default=0.001)
    bt.set_defaults(func=cmd_backtest)

    # --- screen (hand-written strategies) ---
    sc = sub.add_parser("screen", parents=[common], help="Screen current data with hand-written strategies")
    sc.add_argument("--strategy", default="all", choices=list(STRATEGIES.keys()) + ["all"])
    sc.add_argument("--lookback-bars", dest="lookback_bars", type=int, default=1)
    sc.set_defaults(func=cmd_screen)

    # --- shared ML/rule-search options ---
    ml_common = argparse.ArgumentParser(add_help=False)
    ml_common.add_argument("--horizon", type=int, default=10,
                            help="Forward-looking window in trading days (default: 10 ~ 2 weeks)")
    ml_common.add_argument("--up-threshold", dest="up_threshold", type=float, default=3.0,
                            help="Forward return %% to count as a win (default: 3.0)")
    ml_common.add_argument("--down-threshold", dest="down_threshold", type=float, default=-3.0,
                            help="Forward return %% to count as a clear loss (default: -3.0)")
    ml_common.add_argument("--train-frac", dest="train_frac", type=float, default=0.7,
                            help="Fraction of each stock's history used for training (default: 0.7)")

    # --- discover (rule search) ---
    disc = sub.add_parser("discover", parents=[common, ml_common], help="Search for new rule-based strategies")
    disc.add_argument("--max-conditions", dest="max_conditions", type=int, default=3)
    disc.add_argument("--n-candidates", dest="n_candidates", type=int, default=4000)
    disc.add_argument("--min-train-trades", dest="min_train_trades", type=int, default=25)
    disc.add_argument("--min-test-trades", dest="min_test_trades", type=int, default=8)
    disc.add_argument("--top-k", dest="top_k", type=int, default=50)
    disc.add_argument("--save-rules", dest="save_rules", default="rules.pkl",
                       help="Path to save discovered rules for later use in screen-hybrid (default: rules.pkl)")
    disc.set_defaults(func=cmd_discover)

    # --- discovered-rule portfolio backtest ---
    rbt = sub.add_parser(
        "backtest-rules",
        parents=[common, ml_common],
        help="Backtest frozen discovered rules on the final out-of-sample test period",
    )

    rbt.add_argument(
        "--rules",
        default="rules.pkl",
        help="Path to rules saved by discover",
    )

    rbt.add_argument(
        "--max-hold",
        dest="max_hold",
        type=int,
        default=10,
        help="Maximum holding period in trading days (default: 10)",
    )

    rbt.add_argument(
        "--cost-pct",
        dest="cost_pct",
        type=float,
        default=0.001,
        help="Return haircut per completed trade (default: 0.001 = 0.1%%)",
    )

    rbt.add_argument(
        "--initial-capital",
        dest="initial_capital",
        type=float,
        default=100000,
        help="Starting portfolio value (default: 100000)",
    )

    rbt.add_argument(
        "--max-positions",
        dest="max_positions",
        type=int,
        default=10,
        help="Maximum simultaneous positions (default: 10)",
    )

    rbt.set_defaults(func=cmd_backtest_rules)

    # --- train-ml ---
    tr = sub.add_parser("train-ml", parents=[common, ml_common], help="Train the ML classifier")
    tr.add_argument("--n-estimators", dest="n_estimators", type=int, default=300)
    tr.add_argument("--max-depth", dest="max_depth", type=int, default=6)
    tr.add_argument("--model-path", dest="model_path", default="models/rf_model.joblib")
    tr.set_defaults(func=cmd_train_ml)

    # --- screen-hybrid ---
    sh = sub.add_parser("screen-hybrid", parents=[common], help="Screen live data using ML + discovered rules")
    sh.add_argument("--model-path", dest="model_path", default="models/rf_model.joblib")
    sh.add_argument("--rules", default="rules.pkl", help="Path to a rules file saved by `discover`")
    sh.add_argument(
        "--ml-threshold",
        dest="ml_threshold",
        type=float,
        default=2.0,
        help="Minimum predicted forward return percentage for an ML signal (default: 2.0)"
    )
    sh.set_defaults(func=cmd_screen_hybrid)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
