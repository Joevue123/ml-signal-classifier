import numpy as np
import pandas as pd
import pytest

from mlsignal.indicators import adx, bollinger_bands, ema, macd, rsi, sma, stoch_rsi


@pytest.fixture
def uptrend_close():
    return pd.Series(np.linspace(100, 150, 250))


@pytest.fixture
def ohlc_uptrend(uptrend_close):
    close = uptrend_close
    return pd.DataFrame({
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
    })


def test_sma_matches_rolling_mean(uptrend_close):
    result = sma(uptrend_close, 10)
    assert result.iloc[20] == pytest.approx(uptrend_close.iloc[11:21].mean())


def test_ema_reacts_faster_than_sma_to_a_shock():
    close = pd.Series([100.0] * 30 + [130.0] * 5)
    sma_val = sma(close, 10).iloc[-1]
    ema_val = ema(close, 10).iloc[-1]
    assert ema_val > sma_val  # EMA weights the recent jump more heavily


def test_rsi_bounded_zero_to_hundred(uptrend_close):
    result = rsi(uptrend_close).dropna()
    assert (result >= 0).all() and (result <= 100).all()


def test_rsi_high_in_sustained_uptrend(uptrend_close):
    assert rsi(uptrend_close).iloc[-1] > 70


def test_macd_positive_in_uptrend(uptrend_close):
    macd_line, signal_line = macd(uptrend_close)
    assert macd_line.iloc[-1] > 0
    assert macd_line.iloc[-1] > signal_line.iloc[-1]


def test_bollinger_bands_ordered():
    close = pd.Series(np.random.default_rng(1).normal(100, 2, 100))
    lower, mid, upper = bollinger_bands(close)
    valid = lower.notna()
    assert (lower[valid] <= mid[valid]).all()
    assert (mid[valid] <= upper[valid]).all()


def test_stoch_rsi_bounded(uptrend_close):
    result = stoch_rsi(uptrend_close).dropna()
    assert (result >= 0).all() and (result <= 100).all()


def test_adx_plus_di_dominates_in_uptrend(ohlc_uptrend):
    adx_line, plus_di, minus_di = adx(ohlc_uptrend["high"], ohlc_uptrend["low"], ohlc_uptrend["close"])
    assert plus_di.iloc[-1] > minus_di.iloc[-1]
