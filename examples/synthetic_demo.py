"""Runnable demo: does a gradient-boosted classifier trained on the
scanner's own signal features beat the scanner's hand-tuned weighted score
at predicting next-bar direction?

Chronological (not shuffled) train/test split throughout -- shuffling here
would leak future bars' indicator warmup into the training set and overstate
both models, same lookahead concern walk-forward-optimization-framework
(Project #12) exists to guard against more generally.

    python -m examples.synthetic_demo
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlsignal.labels import build_dataset
from mlsignal.model import compare_to_heuristic, train_classifier

N_BARS = 2500
TRAIN_FRACTION = 0.7


def make_synthetic_ohlcv(n_bars: int = N_BARS, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = 0.0002
    log_returns = rng.normal(drift, 0.012, n_bars)
    close = 100 * np.exp(np.cumsum(log_returns))
    close = pd.Series(close)

    open_ = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.001, n_bars))
    high = pd.concat([open_, close], axis=1).max(axis=1) * (1 + np.abs(rng.normal(0, 0.003, n_bars)))
    low = pd.concat([open_, close], axis=1).min(axis=1) * (1 - np.abs(rng.normal(0, 0.003, n_bars)))
    volume = rng.integers(1_000_000, 5_000_000, n_bars)

    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def main() -> None:
    ohlcv = make_synthetic_ohlcv()
    X, y, heuristic_pred = build_dataset(ohlcv)

    split = int(len(X) * TRAIN_FRACTION)
    X_train, y_train = X.iloc[:split], y.iloc[:split]
    X_test, y_test = X.iloc[split:], y.iloc[split:]
    heuristic_test = heuristic_pred.iloc[split:]

    print(f"{len(X):,} usable bars after indicator warmup -- {len(X_train):,} train / {len(X_test):,} test")
    print(f"Test-set base rate (next bar up): {y_test.mean():.1%}\n")

    model = train_classifier(X_train, y_train)
    ml_pred = model.predict(X_test)

    comparison = compare_to_heuristic(y_test, ml_pred, heuristic_test)

    header = f"{'':20s}{'accuracy':>10s}{'precision':>11s}{'recall':>9s}{'f1':>8s}{'roc_auc':>9s}"
    print(header)
    for name, m in comparison.items():
        auc = f"{m.roc_auc:.3f}" if m.roc_auc is not None else "n/a"
        print(f"{name:20s}{m.accuracy:10.1%}{m.precision:11.1%}{m.recall:9.1%}{m.f1:8.1%}{auc:>9s}")

    importances = sorted(zip(X.columns, model.feature_importances_), key=lambda t: t[1], reverse=True)
    print("\nTop 8 features by XGBoost importance:")
    for name, importance in importances[:8]:
        print(f"  {name:20s}{importance:.3f}")


if __name__ == "__main__":
    main()
