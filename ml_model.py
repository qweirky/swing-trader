"""
Random Forest regression model for swing trading.

Target:
    forward_return_atr

This is the 10-trading-day forward return divided by the ATR% at entry.

The model therefore predicts a volatility-normalized future move.

At screening time:
    predicted ATR-multiple * current ATR% = expected return %
"""

import os

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TARGET_COL = "forward_return_atr"


def _xy(
    df: pd.DataFrame,
    feature_cols: list,
):
    required = feature_cols + [
        TARGET_COL,
        "forward_return_pct",
        "atr_pct",
    ]

    d = df.dropna(
        subset=required
    ).copy()

    X = d[feature_cols]

    y = d[TARGET_COL].astype(float)

    return X, y, d


def train_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list,
    n_estimators: int = 300,
    max_depth: int = 6,
    min_samples_leaf: int = 20,
    seed: int = 42,
) -> dict:

    X_train, y_train, train_used = _xy(
        train_df,
        feature_cols,
    )

    X_test, y_test, test_used = _xy(
        test_df,
        feature_cols,
    )

    if X_train.empty or X_test.empty:
        raise ValueError(
            "Not enough data for volatility-normalized regression."
        )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    pred_train_atr = model.predict(
        X_train
    )

    pred_test_atr = model.predict(
        X_test
    )

    # Convert predicted ATR multiples back to expected percentage return.
    pred_test_pct = (
        pred_test_atr
        * test_used["atr_pct"].to_numpy()
    )

    pred_train_pct = (
        pred_train_atr
        * train_used["atr_pct"].to_numpy()
    )

    actual_test_pct = (
        test_used["forward_return_pct"]
        .to_numpy()
    )

    actual_train_pct = (
        train_used["forward_return_pct"]
        .to_numpy()
    )

    # Simple percentage-return baseline:
    # predict the training-set mean forward return.
    baseline_pct = np.full(
        len(actual_test_pct),
        float(actual_train_pct.mean()),
    )

    spearman = pd.Series(
        pred_test_pct
    ).corr(
        pd.Series(actual_test_pct),
        method="spearman",
    )

    directional_accuracy = (
        np.sign(pred_test_pct)
        == np.sign(actual_test_pct)
    ).mean() * 100

    metrics = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),

        "test_mae_pct": round(
            mean_absolute_error(
                actual_test_pct,
                pred_test_pct,
            ),
            3,
        ),

        "test_rmse_pct": round(
            np.sqrt(
                mean_squared_error(
                    actual_test_pct,
                    pred_test_pct,
                )
            ),
            3,
        ),

        "test_r2": round(
            r2_score(
                actual_test_pct,
                pred_test_pct,
            ),
            3,
        ),

        "test_spearman_rank_corr": (
            round(
                float(spearman),
                3,
            )
            if pd.notna(spearman)
            else None
        ),

        "test_directional_accuracy_pct": round(
            float(directional_accuracy),
            1,
        ),

        "test_actual_avg_return_pct": round(
            float(actual_test_pct.mean()),
            3,
        ),

        "test_predicted_avg_return_pct": round(
            float(pred_test_pct.mean()),
            3,
        ),

        "test_baseline_mae_pct": round(
            mean_absolute_error(
                actual_test_pct,
                baseline_pct,
            ),
            3,
        ),

        "train_actual_avg_return_pct": round(
            float(actual_train_pct.mean()),
            3,
        ),
    }

    importances = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    ).reset_index(
        drop=True
    )

    return {
        "model": model,
        "metrics": metrics,
        "feature_importances": importances,
        "feature_cols": feature_cols,
        "target": TARGET_COL,
    }


def return_threshold_table(
    test_df,
    feature_cols,
    model,
    thresholds=(0.0, 1.0, 2.0, 3.0, 4.0),
):
    """
    Descriptive test-set analysis.

    threshold is expected percentage return, not ATR multiple.
    """

    X_test, _, test_used = _xy(
        test_df,
        feature_cols,
    )

    predicted_atr = model.predict(
        X_test
    )

    predicted_pct = (
        predicted_atr
        * test_used["atr_pct"].to_numpy()
    )

    actual_pct = (
        test_used["forward_return_pct"]
        .to_numpy()
    )

    rows = []

    for threshold in thresholds:

        mask = (
            predicted_pct >= threshold
        )

        n = int(mask.sum())

        if n == 0:
            rows.append({
                "predicted_return_threshold_pct": threshold,
                "num_signals": 0,
                "avg_actual_return_pct": None,
                "win_rate_3pct_pct": None,
            })
            continue

        actual = actual_pct[mask]

        rows.append({
            "predicted_return_threshold_pct": threshold,
            "num_signals": n,
            "avg_actual_return_pct": round(
                float(actual.mean()),
                2,
            ),
            "win_rate_3pct_pct": round(
                float(
                    (actual >= 3.0).mean()
                    * 100
                ),
                1,
            ),
        })

    return pd.DataFrame(rows)


def save_model(
    bundle: dict,
    path: str = "models/rf_model.joblib",
):
    directory = os.path.dirname(path)

    if directory:
        os.makedirs(
            directory,
            exist_ok=True,
        )

    joblib.dump(
        bundle,
        path,
    )


def load_model(
    path: str = "models/rf_model.joblib",
) -> dict:
    return joblib.load(path)


def predict_latest(
    bundle: dict,
    latest_rows: pd.DataFrame,
) -> pd.DataFrame:

    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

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
    ].copy()

    out["ml_expected_atr_multiple"] = np.round(
        predicted_atr,
        3,
    )

    out["ml_expected_return_pct"] = np.round(
        expected_return_pct,
        3,
    )

    out = out.sort_values(
        "ml_expected_return_pct",
        ascending=False,
    ).reset_index(
        drop=True
    )

    return out
