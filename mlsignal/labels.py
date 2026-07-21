"""Next-bar-direction labels, and the aligned (X, y, heuristic_pred) dataset
built from a raw OHLCV frame.
"""
from __future__ import annotations

import pandas as pd

from mlsignal.features import build_signal_features
from mlsignal.heuristic import predict_direction


def next_bar_direction(close: pd.Series) -> pd.Series:
    """1 if the *next* bar closes higher than this bar, else 0. The last
    row has no next bar, so it comes out NaN -- trimmed in build_dataset."""
    shifted = close.shift(-1)
    # NaN > x evaluates to False (not NaN), so the boolean cast alone would
    # turn the label-less last row into a false "0" instead of NaN.
    return (shifted > close).astype(float).where(shifted.notna())


def build_dataset(ohlcv: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Returns (X, y, heuristic_pred), all sharing the same index with
    indicator-warmup rows and the label-less final row already dropped --
    every row here is immediately usable for training/evaluation."""
    features = build_signal_features(ohlcv)
    labels = next_bar_direction(ohlcv["close"])

    valid = features.notna().all(axis=1) & labels.notna()
    X = features.loc[valid]
    y = labels.loc[valid].astype(int)
    heuristic_pred = predict_direction(X)

    return X, y, heuristic_pred
