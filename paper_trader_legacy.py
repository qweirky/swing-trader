"""
Paper-trading tracker for the frozen discovered-rule strategy.

This is NOT a live trading system and places NO real orders.

Workflow:
1. Run after market close.
2. If a new rule signal appears, save it as a pending signal.
3. On the next run, the pending signal is entered at that day's OPEN.
4. Hold for up to 10 trading sessions, then exit at CLOSE.
5. Completed trades are saved to paper_trades.csv.
6. Pending/active state is saved to paper_state.json.

Run daily after the market close:
    python paper_trader.py

The strategy/rules are read from rules.pkl and are never modified.
"""

import argparse
import json
import os
import pickle
from datetime import datetime

import pandas as pd

from watchlist import MY_WATCHLIST
from data_fetcher import fetch_many
from prepare import prepare
from feature_engineering import build_features


STATE_FILE = "paper_state.json"
TRADES_FILE = "paper_trades.csv"

MAX_POSITIONS = 10
MAX_HOLD_DAYS = 10


def load_rules(path):
    with open(path, "rb") as f:
        rules = pickle.load(f)

    if not isinstance(rules, pd.DataFrame):
        raise TypeError(
            f"{path} contains {type(rules).__name__}; expected pandas DataFrame."
        )

    return rules


def rule_matches(row, conditions):
    for cond in conditions:
        feature = cond["feature"]
        op = cond["op"]
        threshold = cond["threshold"]

        if feature not in row.index or pd.isna(row[feature]):
            return False

        value = row[feature]

        if op in ("<",):
            ok = value < threshold
        elif op in ("<=",):
            ok = value <= threshold
        elif op in (">",):
            ok = value > threshold
        elif op in (">=",):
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


def parse_conditions(value):
    if isinstance(value, list):
        return value

    if isinstance(value, str):
        return eval(value, {"__builtins__": {}}, {"nan": float("nan")})

    raise TypeError(f"Unsupported conditions type: {type(value).__name__}")


def load_state():
    if not os.path.exists(STATE_FILE):
        return {"pending": [], "active": []}

    with open(STATE_FILE, "r", encoding="utf-8") as f:
        state = json.load(f)

    state.setdefault("pending", [])
    state.setdefault("active", [])
    return state


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def load_trades():
    if not os.path.exists(TRADES_FILE):
        return pd.DataFrame()

    return pd.read_csv(TRADES_FILE)


def append_trade(trade):
    df = pd.DataFrame([trade])

    if os.path.exists(TRADES_FILE):
        df.to_csv(TRADES_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(TRADES_FILE, index=False)


def get_next_position_count(state):
    return len(state["active"]) + len(state["pending"])


def build_latest_signals(raw, rules):
    signals = []

    for ticker, df in raw.items():
        if df is None or df.empty:
            continue

        prepped = prepare(df.copy())
        features = build_features(prepped)

        if features.empty:
            continue

        latest = features.iloc[-1]
        latest_date = features.index[-1]

        for rule_idx, (_, rule_row) in enumerate(rules.iterrows(), start=1):
            conditions = parse_conditions(rule_row["conditions"])

            if rule_matches(latest, conditions):
                signals.append({
                    "ticker": ticker,
                    "signal_date": str(latest_date),
                    "rule_number": rule_idx,
                    "rule_score": float(rule_row.get("rule_score", 0.0)),
                    "rule": str(
                        rule_row.get(
                            "rule",
                            " AND ".join(c.get("desc", str(c)) for c in conditions)
                        )
                    ),
                })

    return signals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=MY_WATCHLIST)
    parser.add_argument("--period", default="1y")
    parser.add_argument("--rules", default="rules.pkl")
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--max-hold", type=int, default=MAX_HOLD_DAYS)
    args = parser.parse_args()

    print(f"Fetching {len(args.tickers)} tickers ({args.period})...")
    raw = fetch_many(args.tickers, period=args.period, interval="1d")
    print(f"  -> got data for {len(raw)}/{len(args.tickers)} tickers")

    rules = load_rules(args.rules)
    state = load_state()

    # Build current daily bars and feature signals.
    latest_rows = {}
    for ticker, df in raw.items():
        if df is not None and not df.empty:
            latest_rows[ticker] = df.iloc[-1]

    if not latest_rows:
        print("No market data available.")
        return

    latest_date = max(
        pd.Timestamp(df.index[-1]) for df in raw.values()
        if df is not None and not df.empty
    )
    date_str = str(latest_date)

    print("\n" + "=" * 90)
    print("PAPER TRADING TRACKER")
    print("=" * 90)
    print(f"Latest market date: {date_str}")
    print(f"Active positions:   {len(state['active'])}/{args.max_positions}")
    print(f"Pending signals:    {len(state['pending'])}")

    # ------------------------------------------------------------
    # 1. Enter pending signals at today's OPEN.
    # ------------------------------------------------------------
    remaining_pending = []

    for p in state["pending"]:
        ticker = p["ticker"]

        if ticker not in raw or raw[ticker] is None or raw[ticker].empty:
            remaining_pending.append(p)
            continue

        df = raw[ticker]
        current_date = pd.Timestamp(df.index[-1])

        if current_date <= pd.Timestamp(p["signal_date"]):
            remaining_pending.append(p)
            continue

        # Only enter on the first trading bar after the signal.
        entry_row = df.iloc[-1]
        entry_date = current_date

        p["entry_date"] = str(entry_date)
        p["entry_price"] = float(entry_row["Open"])
        p["bars_held"] = 0

        state["active"].append(p)

        print(
            f"\nENTERED PAPER: {ticker} | "
            f"entry {entry_date.date()} @ {float(entry_row['Open']):.2f} | "
            f"rule #{p['rule_number']}"
        )

    state["pending"] = remaining_pending

    # ------------------------------------------------------------
    # 2. Update active positions using today's CLOSE.
    # ------------------------------------------------------------
    still_active = []

    for p in state["active"]:
        ticker = p["ticker"]

        if ticker not in raw or raw[ticker] is None or raw[ticker].empty:
            still_active.append(p)
            continue

        df = raw[ticker]

        entry_date = pd.Timestamp(p["entry_date"])
        current_date = pd.Timestamp(df.index[-1])

        try:
            entry_pos = df.index.get_loc(entry_date)
            current_pos = len(df) - 1
            bars_held = current_pos - entry_pos
        except KeyError:
            still_active.append(p)
            continue

        p["bars_held"] = int(bars_held)
        current_close = float(df.iloc[-1]["Close"])

        # Exit after max_hold trading sessions.
        if bars_held >= args.max_hold:
            entry_price = float(p["entry_price"])
            raw_return = (current_close / entry_price - 1.0) * 100.0
            net_return = raw_return - 0.10  # same 0.10% round-trip haircut

            trade = {
                "ticker": ticker,
                "rule_number": p["rule_number"],
                "signal_date": p["signal_date"],
                "entry_date": p["entry_date"],
                "exit_date": str(current_date),
                "entry_price": entry_price,
                "exit_price": current_close,
                "bars_held": bars_held,
                "raw_return_pct": raw_return,
                "return_pct": net_return,
                "rule_score": p["rule_score"],
                "rule": p["rule"],
            }

            append_trade(trade)

            print(
                f"\nEXITED PAPER: {ticker} | "
                f"{bars_held} days | "
                f"return {net_return:.2f}%"
            )
        else:
            still_active.append(p)

    state["active"] = still_active

    # ------------------------------------------------------------
    # 3. Generate new signals from today's completed bar.
    # ------------------------------------------------------------
    current_signals = build_latest_signals(raw, rules)

    # A signal is only new if it hasn't already been stored.
    existing_keys = {
        (p["ticker"], p["signal_date"])
        for p in state["pending"] + state["active"]
    }

    candidates = [
        s for s in current_signals
        if (s["ticker"], s["signal_date"]) not in existing_keys
    ]

    # One best rule per ticker, then highest rule score first.
    best_by_ticker = {}
    for s in candidates:
        old = best_by_ticker.get(s["ticker"])
        if old is None or s["rule_score"] > old["rule_score"]:
            best_by_ticker[s["ticker"]] = s

    candidates = sorted(
        best_by_ticker.values(),
        key=lambda x: x["rule_score"],
        reverse=True,
    )

    available_slots = max(0, args.max_positions - len(state["active"]) - len(state["pending"]))

    for s in candidates[:available_slots]:
        state["pending"].append(s)

        print(
            f"\nNEW PAPER SIGNAL: {s['ticker']} | "
            f"signal {s['signal_date']} | "
            f"rule #{s['rule_number']} | "
            f"score {s['rule_score']:.3f}"
        )
        print(f"  {s['rule']}")

    skipped = max(0, len(candidates) - available_slots)
    if skipped:
        print(f"\n{skipped} signal(s) skipped because max positions was reached.")

    save_state(state)

    # ------------------------------------------------------------
    # 4. Summary.
    # ------------------------------------------------------------
    trades = load_trades()

    print("\n" + "=" * 90)
    print("PAPER STATUS")
    print("=" * 90)
    print(f"Active positions: {len(state['active'])}")
    print(f"Pending signals:  {len(state['pending'])}")
    print(f"Completed trades: {len(trades)}")

    if state["pending"]:
        print("\nPending — intended next-day OPEN entry:")
        for p in state["pending"]:
            print(
                f"  {p['ticker']} | rule #{p['rule_number']} | "
                f"score {p['rule_score']:.3f}"
            )

    if state["active"]:
        print("\nActive positions:")
        for p in state["active"]:
            ticker = p["ticker"]
            close = float(raw[ticker].iloc[-1]["Close"]) if ticker in raw else None
            entry = float(p["entry_price"])
            unrealized = ((close / entry) - 1.0) * 100.0 if close is not None else None

            print(
                f"  {ticker} | entry {p['entry_date']} @ {entry:.2f} | "
                f"bars {p['bars_held']}/{args.max_hold} | "
                f"unrealized {unrealized:.2f}%"
            )

    print("\nState saved to:")
    print(f"  {STATE_FILE}")
    print(f"Trades saved to:")
    print(f"  {TRADES_FILE}")


if __name__ == "__main__":
    main()
