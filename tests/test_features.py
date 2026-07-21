import numpy as np
import pandas as pd
import pytest

from mlsignal.features import POINTS, build_signal_features


def _uptrend_ohlcv(n=260):
    close = pd.Series(np.linspace(100, 200, n))
    return pd.DataFrame({
        "open": close - 0.3,
        "high": close + 0.6,
        "low": close - 0.6,
        "close": close,
        "volume": 1_000_000,
    })


def test_warmup_rows_are_nan():
    features = build_signal_features(_uptrend_ohlcv())
    assert features.iloc[0].isna().all()
    assert features.iloc[198].isna().all()  # sma200's first valid value is at index 199 (200 observations)


def test_all_columns_are_binary_after_warmup():
    features = build_signal_features(_uptrend_ohlcv())
    tail = features.dropna()
    for col in tail.columns:
        assert set(tail[col].unique()) <= {0, 1}


def test_sustained_uptrend_activates_bull_signals_not_bear():
    features = build_signal_features(_uptrend_ohlcv())
    last = features.dropna().iloc[-1]

    assert last["sma20_bull"] == 1
    assert last["sma20_bear"] == 0
    assert last["ema9_bull"] == 1
    assert last["rsi_bull"] == 1
    assert last["rsi_bear"] == 0
    assert last["macd_bull"] == 1


def test_every_points_key_has_a_matching_feature_column():
    features = build_signal_features(_uptrend_ohlcv())
    for key in POINTS:
        matches = [c for c in features.columns if c.startswith(key)]
        assert matches, f"no feature column found for POINTS key {key!r}"


def test_downtrend_activates_bear_signals():
    close = pd.Series(np.linspace(200, 100, 260))
    ohlcv = pd.DataFrame({
        "open": close + 0.3, "high": close + 0.6, "low": close - 0.6, "close": close, "volume": 1_000_000,
    })
    last = build_signal_features(ohlcv).dropna().iloc[-1]

    assert last["sma20_bear"] == 1
    assert last["rsi_bear"] == 1
    assert last["macd_bear"] == 1
