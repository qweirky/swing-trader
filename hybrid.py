"""
Hybrid swing-trading screen.

Combines:
    - ML expected 10-day return %
    - discovered rule matches

The ML threshold is expressed in expected percentage return.
"""

import pandas as pd

from rule_search import rule_to_entry_fn

def top_ml_features(
    feature_importances: pd.DataFrame,
    k: int = 12
) -> list:
    return feature_importances.head(k)["feature"].tolist()

def combined_screen(
    latest_rows: pd.DataFrame,
    ml_bundle: dict,
    top_rules: pd.DataFrame,
    ml_threshold: float = 2.0,
) -> pd.DataFrame:

    model = ml_bundle["model"]
    feature_cols = ml_bundle["feature_cols"]

    X = latest_rows[
        feature_cols
    ]

    predicted_atr = model.predict(X)

    expected_return_pct = (
        predicted_atr
        * latest_rows["atr_pct"].to_numpy()
    )

    out = latest_rows[
        ["ticker", "date", "Close"]
    ].copy().reset_index(
        drop=True
    )

    out["ml_expected_atr_multiple"] = (
        pd.Series(
            predicted_atr
        )
        .round(3)
        .values
    )

    out["ml_expected_return_pct"] = (
        pd.Series(
            expected_return_pct
        )
        .round(3)
        .values
    )

    out["ml_flag"] = (
        out["ml_expected_return_pct"]
        >= ml_threshold
    )

    rule_hit_counts = [
        0 for _ in range(
            len(latest_rows)
        )
    ]

    matched_rule_names = [
        [] for _ in range(
            len(latest_rows)
        )
    ]

    if (
        top_rules is not None
        and not top_rules.empty
    ):

        for _, rule_row in top_rules.iterrows():

            entry_fn = rule_to_entry_fn(
                rule_row["conditions"]
            )

            fired = entry_fn(
                latest_rows
            )

            print(
                f"Rule: {rule_row['rule']}\n"
                f"  Current matches: "
                f"{int(fired.sum())}"
            )

            fired_values = (
                fired.to_numpy()
            )

            for pos, is_fired in enumerate(
                fired_values
            ):

                if is_fired:

                    rule_hit_counts[pos] += 1

                    matched_rule_names[
                        pos
                    ].append(
                        rule_row["rule"]
                    )

    out["rules_matched_count"] = (
        rule_hit_counts
    )

    out["matched_rules"] = [
        " | ".join(names)
        if names
        else "NONE"
        for names in matched_rule_names
    ]

    out["consensus"] = (
        out["ml_flag"]
        & (
            out["rules_matched_count"]
            > 0
        )
    )

    out = out.sort_values(
        by=[
            "consensus",
            "ml_expected_return_pct",
            "rules_matched_count",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    ).reset_index(
        drop=True
    )

    return out
