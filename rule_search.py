"""
Rule-combination search for swing trading.

Workflow:
    1. Use the first part of the existing TRAIN set to discover candidate rules.
    2. Evaluate candidates across multiple chronological validation windows.
    3. Select rules using validation consistency, not the final TEST set.
    4. Evaluate the selected rules once on the untouched final TEST set.

The final test set is never used to choose rules.
"""

import random
import numpy as np
import pandas as pd


BOOLEAN_FEATURES = {
    "bullish_engulfing",
    "bearish_engulfing",
    "hammer",
    "doji",
    "breakout20",
    "breakdown20",
}


def generate_atomic_conditions(train_df: pd.DataFrame, feature_cols: list) -> list:
    conditions = []
    percentiles = [15, 25, 40, 60, 75, 85]

    for feat in feature_cols:
        series = train_df[feat].dropna()
        if series.empty:
            continue

        if feat in BOOLEAN_FEATURES:
            conditions.append({
                "feature": feat,
                "op": "==1",
                "threshold": 1,
                "desc": f"{feat} == True",
            })
            continue

        if series.nunique() < 5:
            continue

        for p in percentiles:
            thr = np.percentile(series, p)
            if p < 50:
                conditions.append({
                    "feature": feat,
                    "op": "<",
                    "threshold": thr,
                    "desc": f"{feat} < {thr:.2f} ({p}th pct)",
                })
            else:
                conditions.append({
                    "feature": feat,
                    "op": ">",
                    "threshold": thr,
                    "desc": f"{feat} > {thr:.2f} ({p}th pct)",
                })

    return conditions


def _condition_mask(df: pd.DataFrame, cond: dict) -> pd.Series:
    series = df[cond["feature"]]

    if cond["op"] == "<":
        return series < cond["threshold"]
    if cond["op"] == ">":
        return series > cond["threshold"]
    return series == 1


def _evaluate_mask(df: pd.DataFrame, mask: pd.Series, up_threshold_pct: float) -> dict:
    hit = df.loc[mask.fillna(False)]
    n = len(hit)

    if n == 0:
        return {
            "num_trades": 0,
            "win_rate": None,
            "avg_return_pct": None,
        }

    return {
        "num_trades": n,
        "win_rate": round(
            (hit["forward_return_pct"] >= up_threshold_pct).mean() * 100, 1
        ),
        "avg_return_pct": round(hit["forward_return_pct"].mean(), 2),
    }


def _rule_score(stats: dict, min_trades: int) -> float:
    if stats["num_trades"] <= 0:
        return -999999

    evidence = min(
        1.0,
        np.sqrt(stats["num_trades"] / max(min_trades, 1))
    )

    return (
        0.60 * stats["win_rate"]
        + 0.40 * stats["avg_return_pct"] * 10
    ) * evidence


def _condition_key(conds):
    return tuple(
        sorted(
            (
                c["feature"],
                c["op"],
                round(float(c["threshold"]), 4),
            )
            for c in conds
        )
    )


def _make_walk_forward_windows(
    train_df: pd.DataFrame,
    discovery_frac: float = 0.60,
    n_windows: int = 4,
):
    """
    Split each ticker chronologically.

    First 60%:
        rule discovery

    Remaining 40%:
        four chronological validation windows.

    All chunks remain pandas DataFrames.
    """
    discovery_parts = []
    window_parts = [[] for _ in range(n_windows)]

    for ticker, group in train_df.groupby("ticker"):
        group = group.sort_index()

        if len(group) < 20:
            continue

        discovery_end = int(len(group) * discovery_frac)

        discovery = group.iloc[:discovery_end].copy()
        remaining = group.iloc[discovery_end:].copy()

        if len(remaining) < n_windows:
            continue

        discovery_parts.append(discovery)

        # Split by integer row boundaries, not np.array_split().
        # This guarantees every chunk is still a DataFrame.
        boundaries = np.linspace(
            0,
            len(remaining),
            n_windows + 1,
            dtype=int,
        )

        for i in range(n_windows):
            start = int(boundaries[i])
            end = int(boundaries[i + 1])

            chunk = remaining.iloc[start:end].copy()

            if not chunk.empty:
                window_parts[i].append(chunk)

    if not discovery_parts:
        return train_df.copy(), []

    discovery_df = pd.concat(
        discovery_parts,
        axis=0,
    )

    validation_windows = []

    for parts in window_parts:
        if parts:
            validation_windows.append(
                pd.concat(parts, axis=0)
            )
        else:
            validation_windows.append(
                pd.DataFrame()
            )

    return discovery_df, validation_windows

def search(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list,
    max_conditions: int = 3,
    n_candidates: int = 4000,
    min_train_trades: int = 25,
    min_test_trades: int = 8,
    up_threshold_pct: float = 3.0,
    top_k: int = 50,
    seed: int = 42,
) -> pd.DataFrame:

    rng = random.Random(seed)

    # ---------------------------------------------------------
    # WALK-FORWARD SPLIT INSIDE THE EXISTING TRAIN SET
    # ---------------------------------------------------------
    discovery_df, validation_windows = _make_walk_forward_windows(
        train_df,
        discovery_frac=0.60,
        n_windows=4,
    )

    validation_windows = [
        w for w in validation_windows
        if not w.empty
    ]

    if not validation_windows:
        return pd.DataFrame()

    print(
        f"Rule search split: {len(discovery_df)} discovery rows / "
        f"{sum(len(w) for w in validation_windows)} validation rows "
        f"across {len(validation_windows)} windows"
    )

    # ---------------------------------------------------------
    # GENERATE CONDITIONS ONLY FROM DISCOVERY DATA
    # ---------------------------------------------------------
    atomic = generate_atomic_conditions(
        discovery_df,
        feature_cols,
    )

    by_feature = {}
    for c in atomic:
        by_feature.setdefault(c["feature"], []).append(c)

    feature_names = list(by_feature.keys())
    if not feature_names:
        return pd.DataFrame()

    # ---------------------------------------------------------
    # GENERATE CANDIDATES
    # ---------------------------------------------------------
    seen_combos = set()
    candidates = []

    attempts = 0
    max_attempts = n_candidates * 10

    while len(candidates) < n_candidates and attempts < max_attempts:
        attempts += 1

        if max_conditions >= 3:
            k = rng.choices(
                [1, 2, 3],
                weights=[0.30, 0.50, 0.20],
                k=1,
            )[0]
        else:
            k = rng.choice(list(range(1, max_conditions + 1)))

        if len(feature_names) < k:
            continue

        chosen_features = rng.sample(feature_names, k)
        conds = [rng.choice(by_feature[f]) for f in chosen_features]

        key = _condition_key(conds)
        if key in seen_combos:
            continue

        seen_combos.add(key)
        candidates.append(conds)

    # ---------------------------------------------------------
    # DISCOVERY STAGE
    # ---------------------------------------------------------
    train_results = []

    for conds in candidates:
        mask = pd.Series(True, index=discovery_df.index)

        for c in conds:
            mask &= _condition_mask(discovery_df, c)

        stats = _evaluate_mask(
            discovery_df,
            mask,
            up_threshold_pct,
        )

        if stats["num_trades"] < min_train_trades:
            continue

        score = _rule_score(stats, min_train_trades)
        train_results.append((conds, stats, score))

    if not train_results:
        return pd.DataFrame()

    train_results.sort(key=lambda x: x[2], reverse=True)

    shortlist = train_results[:max(top_k * 10, 300)]

    # ---------------------------------------------------------
    # WALK-FORWARD VALIDATION
    # ---------------------------------------------------------
    validation_results = []

    for conds, discovery_stats, discovery_score in shortlist:
        window_stats = []

        for window in validation_windows:
            mask = pd.Series(True, index=window.index)

            for c in conds:
                mask &= _condition_mask(window, c)

            stats = _evaluate_mask(
                window,
                mask,
                up_threshold_pct,
            )
            window_stats.append(stats)

        # Require at least min_test_trades in the aggregate
        # validation period.
        total_validation_trades = sum(
            s["num_trades"] for s in window_stats
        )

        if total_validation_trades < min_test_trades:
            continue

        valid_stats = [
            s for s in window_stats
            if s["num_trades"] > 0
        ]

        if not valid_stats:
            continue

        # Stricter swing-trading quality gate:
        # require at least +1% aggregate validation return
        # and positive average return in at least 3 of 4
        # validation windows.
        positive_return_windows = sum(
            s["avg_return_pct"] > 0
            for s in valid_stats
        )

        aggregate_validation_return = np.average(
            [s["avg_return_pct"] for s in valid_stats],
            weights=[s["num_trades"] for s in valid_stats],
        )

        if aggregate_validation_return < 1.0:
            continue

        if positive_return_windows < 3:
            continue

        # Aggregate validation performance weighted by number of trades.
        total_wins = sum(
            s["num_trades"] * s["win_rate"] / 100
            for s in valid_stats
        )
        validation_win_rate = (
            total_wins / total_validation_trades * 100
        )

        validation_avg_return = aggregate_validation_return

        # Consistency: fraction of validation windows with
        # positive average forward return.
        positive_windows = sum(
            s["avg_return_pct"] > 0
            for s in valid_stats
        )
        consistency = positive_windows / len(validation_windows)

        # Stability: how much the validation win rate varies
        # between windows. Lower variation is better.
        window_wrs = [s["win_rate"] for s in valid_stats]
        win_rate_std = float(np.std(window_wrs))

        # Penalize large train -> validation degradation.
        win_rate_drop = (
            discovery_stats["win_rate"]
            - validation_win_rate
        )
        stability_penalty = max(0, win_rate_drop)

        evidence = min(
            1.0,
            np.sqrt(
                total_validation_trades
                / max(min_test_trades * 2, 1)
            ),
        )

        # Swing-oriented validation score:
        # return + win rate + consistency, with penalties for
        # train/validation degradation and unstable windows.
        validation_score = (
            0.35 * validation_win_rate
            + 0.40 * validation_avg_return * 10
            + 10.0 * consistency
            - 0.10 * stability_penalty
            - 0.10 * win_rate_std
        ) * evidence

        validation_results.append({
            "conditions": conds,

            "discovery_trades": discovery_stats["num_trades"],
            "discovery_win_rate": discovery_stats["win_rate"],
            "discovery_avg_return_pct": discovery_stats["avg_return_pct"],

            "validation_trades": total_validation_trades,
            "validation_win_rate": round(validation_win_rate, 1),
            "validation_avg_return_pct": round(
                float(validation_avg_return), 2
            ),

            "validation_consistency": round(consistency, 2),
            "validation_win_rate_std": round(win_rate_std, 1),
            "validation_win_rate_drop": round(
                win_rate_drop, 1
            ),

            "validation_score": round(
                validation_score, 3
            ),
        })

    if not validation_results:
        return pd.DataFrame()

    validation_result = pd.DataFrame(validation_results)

    validation_result = validation_result.sort_values(
        by=[
            "validation_score",
            "validation_trades",
            "validation_avg_return_pct",
        ],
        ascending=False,
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # SELECT DIVERSE RULES USING VALIDATION ONLY
    # ---------------------------------------------------------
    selected = []
    used_features = set()

    for _, row in validation_result.iterrows():
        features = frozenset(
            c["feature"] for c in row["conditions"]
        )

        if len(selected) >= 10:
            overlap = len(features & used_features)
            if overlap >= len(features) and len(features) > 1:
                continue

        selected.append(row)
        used_features.update(features)

        if len(selected) >= top_k:
            break

    if not selected:
        return pd.DataFrame()

    selected_df = pd.DataFrame(selected)

    # ---------------------------------------------------------
    # FINAL TEST
    # Selected rules are now frozen.
    # Test data is used only for final measurement.
    # ---------------------------------------------------------
    final_rows = []

    for _, row in selected_df.iterrows():
        conds = row["conditions"]

        mask = pd.Series(True, index=test_df.index)
        for c in conds:
            mask &= _condition_mask(test_df, c)

        test_stats = _evaluate_mask(
            test_df,
            mask,
            up_threshold_pct,
        )

        final_rows.append({
            "rule": " AND ".join(
                c["desc"] for c in conds
            ),
            "conditions": conds,

            "train_trades": row["discovery_trades"],
            "train_win_rate": row["discovery_win_rate"],
            "train_avg_return_pct": row["discovery_avg_return_pct"],

            "validation_trades": row["validation_trades"],
            "validation_win_rate": row["validation_win_rate"],
            "validation_avg_return_pct": row[
                "validation_avg_return_pct"
            ],
            "validation_consistency": row[
                "validation_consistency"
            ],
            "validation_win_rate_std": row[
                "validation_win_rate_std"
            ],

            "test_trades": test_stats["num_trades"],
            "test_win_rate": test_stats["win_rate"],
            "test_avg_return_pct": test_stats["avg_return_pct"],

            "win_rate_drop": round(
                row["discovery_win_rate"]
                - (
                    test_stats["win_rate"]
                    if test_stats["win_rate"] is not None
                    else 0
                ),
                1,
            ),

            "rule_score": row["validation_score"],
        })

    result = pd.DataFrame(final_rows)

    if result.empty:
        return result

    return result.reset_index(drop=True)


def rule_to_entry_fn(conditions: list):
    """Converts a discovered rule into a reusable entry function."""

    def entry_fn(features_df: pd.DataFrame) -> pd.Series:
        mask = pd.Series(
            True,
            index=features_df.index,
        )

        for c in conditions:
            mask &= _condition_mask(
                features_df,
                c,
            )

        return mask.fillna(False)

    return entry_fn
