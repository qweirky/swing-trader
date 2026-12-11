"""
Portfolio backtester for discovered swing-trading rules.

Important:
- Rules are assumed to be frozen before this backtest.
- Entries are restricted to the FINAL TEST PERIOD used by dataset.py.
- Each stock can have at most one open position.
- Multiple stocks can be held simultaneously.
- Entry/exit use Close, matching the existing backtester.py convention.
- A fixed cost haircut is applied to each completed trade.
- If more signals exist than max_positions, highest validation rule_score
  signals are selected. rule_score comes from validation only.
"""

import numpy as np
import pandas as pd

from prepare import prepare
from feature_engineering import build_features
from rule_search import rule_to_entry_fn


def _rule_name(row):
    return str(row.get("rule", "discovered_rule"))


def _build_signals(raw_data, rules, test_df):
    """
    Build one signal table from the frozen rules.

    Only dates belonging to each ticker's final test set are eligible
    for entry.
    """
    all_signals = []

    if rules is None or rules.empty:
        return pd.DataFrame()

    for ticker, raw in raw_data.items():
        if ticker not in set(test_df["ticker"].unique()):
            continue

        prepared = prepare(raw)
        features = build_features(prepared)

        ticker_test = test_df[
            test_df["ticker"] == ticker
        ]

        if ticker_test.empty:
            continue

        eligible_dates = set(ticker_test.index)

        # Align by timestamp/date exactly as the feature frame uses it.
        eligible_mask = features.index.isin(eligible_dates)

        if not eligible_mask.any():
            continue

        eligible = features.loc[eligible_mask].copy()

        rule_hits = []
        for _, rule_row in rules.iterrows():
            entry_fn = rule_to_entry_fn(rule_row["conditions"])
            fired = entry_fn(eligible).to_numpy()

            for pos, is_fired in enumerate(fired):
                if is_fired:
                    rule_hits.append({
                        "ticker": ticker,
                        "date": eligible.index[pos],
                        "rule": _rule_name(rule_row),
                        "rule_score": float(
                            rule_row.get("rule_score", 0.0)
                        ),
                    })

        if rule_hits:
            all_signals.extend(rule_hits)

    if not all_signals:
        return pd.DataFrame()

    signals = pd.DataFrame(all_signals)

    # If several rules fire for the same stock/date, keep the strongest
    # validation-scored rule as the representative signal.
    signals = signals.sort_values(
        ["date", "ticker", "rule_score"],
        ascending=[True, True, False],
    )

    signals = signals.drop_duplicates(
        subset=["ticker", "date"],
        keep="first",
    )

    return signals.reset_index(drop=True)


def backtest_discovered_rules(
    raw_data,
    rules,
    test_df,
    max_hold=10,
    cost_pct=0.001,
    initial_capital=100000.0,
    max_positions=10,
):
    """
    Portfolio-level backtest of frozen discovered rules.

    Entries are allowed only during the final test period.
    max_positions controls simultaneous positions.
    """
    signals = _build_signals(
        raw_data,
        rules,
        test_df,
    )

    if signals.empty:
        return {
            "metrics": {},
            "trades": pd.DataFrame(),
            "equity_curve": pd.DataFrame(),
            "signals": signals,
        }

    # Prepare OHLC series for every ticker.
    prices = {}
    opens = {}
    for ticker, raw in raw_data.items():
        df = prepare(raw)
        prices[ticker] = df["Close"].astype(float)
        opens[ticker] = df["Open"].astype(float)

    all_dates = sorted(
        set().union(
            *[set(s.index) for s in prices.values()]
        )
    )

    # A signal is generated from the completed signal-day close.
    # Therefore, execute it at the NEXT trading day's open to avoid
    # same-bar look-ahead / execution optimism.
    signal_by_date = {}
    for row in signals.to_dict("records"):
        ticker = row["ticker"]
        signal_date = row["date"]
        ticker_dates = prices[ticker].index

        future_dates = ticker_dates[ticker_dates > signal_date]
        if len(future_dates) == 0:
            continue

        entry_date = future_dates[0]
        row["signal_date"] = signal_date
        row["date"] = entry_date
        signal_by_date.setdefault(entry_date, []).append(row)

    # Evaluate portfolio performance from the beginning of the
    # final-test period, not from the beginning of the 5y download.
    evaluation_start = min(test_df.index)
    all_dates = [
        d for d in all_dates
        if d >= evaluation_start
    ]

    initial = float(initial_capital)
    cash = initial

    # ticker -> position dict
    positions = {}

    trades = []
    equity_rows = []

    # Precompute integer bar positions per ticker for holding-period exits.
    bar_positions = {}
    for ticker, series in prices.items():
        bar_positions[ticker] = {
            date: i
            for i, date in enumerate(series.index)
        }

    def close_position(ticker, date, forced=False):
        nonlocal cash

        pos = positions.pop(ticker)

        series = prices[ticker]

        # Exit on the first available close at/after target date.
        future = series.loc[series.index >= date]

        if future.empty:
            exit_date = series.index[-1]
        else:
            exit_date = future.index[0]

        exit_price = float(series.loc[exit_date])

        raw_return = (
            exit_price - pos["entry_price"]
        ) / pos["entry_price"]

        net_return = raw_return - cost_pct

        exit_value = (
            pos["allocation"]
            * (1.0 + net_return)
        )

        cash += exit_value

        exit_i = bar_positions[ticker].get(
            exit_date,
            pos["entry_bar"],
        )

        trades.append({
            "ticker": ticker,
            "signal_date": pos.get("signal_date"),
            "entry_date": pos["entry_date"],
            "exit_date": exit_date,
            "entry_price": round(pos["entry_price"], 2),
            "exit_price": round(exit_price, 2),
            "bars_held": int(
                max(0, exit_i - pos["entry_bar"])
            ),
            "raw_return_pct": round(
                raw_return * 100,
                2,
            ),
            "return_pct": round(
                net_return * 100,
                2,
            ),
            "win": bool(net_return > 0),
            "rule": pos["rule"],
            "forced_exit": bool(forced),
        })

        return exit_date

    for date in all_dates:

        # ---------------------------------------------------------
        # EXIT positions whose holding period has completed.
        # ---------------------------------------------------------
        to_exit = []

        for ticker, pos in positions.items():
            series = prices[ticker]
            entry_i = bar_positions[ticker].get(
                pos["entry_date"]
            )
            current_i = bar_positions[ticker].get(date)

            if (
                entry_i is not None
                and current_i is not None
                and current_i - entry_i >= max_hold
            ):
                to_exit.append(ticker)

        for ticker in to_exit:
            close_position(
                ticker,
                date,
                forced=False,
            )

        # ---------------------------------------------------------
        # ENTER new signals.
        # ---------------------------------------------------------
        candidates = signal_by_date.get(date, [])

        if candidates:
            available_slots = (
                max_positions - len(positions)
            )

            if available_slots > 0:

                # Highest validation score first.
                candidates = sorted(
                    candidates,
                    key=lambda x: x["rule_score"],
                    reverse=True,
                )

                for candidate in candidates:

                    if available_slots <= 0:
                        break

                    ticker = candidate["ticker"]

                    if ticker in positions:
                        continue

                    series = prices[ticker]

                    if date not in series.index:
                        continue

                    if date not in opens[ticker].index:
                        continue

                    entry_price = float(
                        opens[ticker].loc[date]
                    )

                    if entry_price <= 0:
                        continue

                    # Equal capital per maximum position.
                    allocation = (
                        initial
                        / max_positions
                    )

                    if cash < allocation:
                        continue

                    cash -= allocation

                    entry_i = bar_positions[ticker][date]

                    positions[ticker] = {
                        "signal_date": candidate.get("signal_date"),
                        "entry_date": date,
                        "entry_price": entry_price,
                        "entry_bar": entry_i,
                        "exit_bar": entry_i + max_hold,
                        "allocation": allocation,
                        "rule": candidate["rule"],
                    }

                    available_slots -= 1

        # ---------------------------------------------------------
        # Mark portfolio to market at today's close.
        # ---------------------------------------------------------
        equity = cash

        for ticker, pos in positions.items():
            series = prices[ticker]

            available = series.loc[
                series.index <= date
            ]

            if available.empty:
                continue

            current_price = float(
                available.iloc[-1]
            )

            market_value = (
                pos["allocation"]
                * current_price
                / pos["entry_price"]
            )

            equity += market_value

        equity_rows.append({
            "date": date,
            "equity": equity,
            "cash": cash,
            "open_positions": len(positions),
        })

    # Force-close any positions still open at the end.
    if positions:
        final_dates = {
            ticker: prices[ticker].index[-1]
            for ticker in positions
        }

        for ticker in list(positions.keys()):
            close_position(
                ticker,
                final_dates[ticker],
                forced=True,
            )

        final_equity = cash
    else:
        final_equity = (
            equity_rows[-1]["equity"]
            if equity_rows
            else initial
        )

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)

    if not equity_df.empty:
        equity_df["date"] = pd.to_datetime(
            equity_df["date"]
        )

        equity_df["daily_return"] = (
            equity_df["equity"]
            .pct_change()
            .fillna(0.0)
        )

        running_max = (
            equity_df["equity"]
            .cummax()
        )

        equity_df["drawdown_pct"] = (
            equity_df["equity"]
            / running_max
            - 1.0
        ) * 100

        max_drawdown = float(
            equity_df["drawdown_pct"].min()
        )

        daily_returns = (
            equity_df["daily_return"]
        )

        daily_std = float(
            daily_returns.std()
        )

        sharpe = (
            float(
                daily_returns.mean()
                / daily_std
                * np.sqrt(252)
            )
            if daily_std > 0
            else None
        )

        elapsed_days = max(
            1,
            (
                equity_df["date"].iloc[-1]
                - equity_df["date"].iloc[0]
            ).days,
        )

        years = elapsed_days / 365.25

        annualized_return = (
            (
                final_equity / initial
            ) ** (1 / years)
            - 1
        ) * 100 if years > 0 else None

    else:
        max_drawdown = None
        sharpe = None
        annualized_return = None

    if trades_df.empty:
        win_rate = None
        avg_trade = None
        profit_factor = None
        total_return = (
            final_equity / initial - 1
        ) * 100
    else:
        returns = trades_df[
            "return_pct"
        ].astype(float)

        wins = returns[returns > 0]
        losses = returns[returns <= 0]

        win_rate = (
            len(wins) / len(returns) * 100
        )

        avg_trade = float(
            returns.mean()
        )

        gross_profit = float(
            wins.sum()
        )

        gross_loss = abs(float(
            losses.sum()
        ))

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else None
        )

        total_return = (
            final_equity / initial - 1
        ) * 100

    metrics = {
        "initial_capital": round(initial, 2),
        "final_capital": round(final_equity, 2),
        "total_return_pct": round(total_return, 2),
        "annualized_return_pct": (
            round(annualized_return, 2)
            if annualized_return is not None
            else None
        ),
        "max_drawdown_pct": round(
            max_drawdown,
            2,
        ) if max_drawdown is not None else None,
        "sharpe_ratio": (
            round(sharpe, 3)
            if sharpe is not None
            else None
        ),
        "num_trades": int(
            len(trades_df)
        ),
        "win_rate_pct": (
            round(win_rate, 1)
            if win_rate is not None
            else None
        ),
        "avg_trade_return_pct": (
            round(avg_trade, 2)
            if avg_trade is not None
            else None
        ),
        "profit_factor": (
            round(profit_factor, 3)
            if profit_factor is not None
            else None
        ),
        "max_positions": max_positions,
        "max_hold_days": max_hold,
        "cost_pct_per_trade": cost_pct,
        "test_signal_count": int(
            len(signals)
        ),
    }

    return {
        "metrics": metrics,
        "trades": trades_df,
        "equity_curve": equity_df,
        "signals": signals,
    }
