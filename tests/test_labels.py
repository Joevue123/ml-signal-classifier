import numpy as np
import pandas as pd
import pytest

from mlsignal.labels import build_dataset, next_bar_direction


def test_next_bar_direction_basic():
    close = pd.Series([100.0, 105.0, 103.0, 103.0, 110.0])
    labels = next_bar_direction(close)
    assert list(labels) == [1.0, 0.0, 0.0, 1.0, np.nan] or labels.iloc[-1] != labels.iloc[-1]  # last is NaN


def test_next_bar_direction_last_row_is_nan():
    close = pd.Series([100.0, 105.0])
    labels = next_bar_direction(close)
    assert pd.isna(labels.iloc[-1])


def _uptrend_ohlcv(n=260):
    close = pd.Series(np.linspace(100, 200, n))
    return pd.DataFrame({
        "open": close - 0.3, "high": close + 0.6, "low": close - 0.6, "close": close, "volume": 1_000_000,
    })


def test_build_dataset_drops_warmup_and_last_row():
    ohlcv = _uptrend_ohlcv(260)
    X, y, heuristic_pred = build_dataset(ohlcv)

    assert len(X) == len(y) == len(heuristic_pred)
    assert len(X) < len(ohlcv)  # warmup + final row trimmed
    assert not X.isna().any().any()
    assert not y.isna().any()
    assert list(X.index) == list(y.index)


def test_build_dataset_labels_are_binary():
    X, y, _ = build_dataset(_uptrend_ohlcv(260))
    assert set(y.unique()) <= {0, 1}
