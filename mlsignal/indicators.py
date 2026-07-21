"""Standard technical indicators, hand-rolled from OHLCV rather than pulled
in from a TA library -- same "reproducible from raw inputs alone" reasoning
as the Black-Scholes math in options-greeks-analyzer (Project #2) and
options-credit-spread-screener (Project #16).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    # avg_loss == 0 means no losses at all in the lookback -- RS is infinite,
    # so RSI is 100 (or 50 if there were no gains either, i.e. a flat price),
    # not undefined.
    no_loss = avg_loss == 0
    return result.where(~no_loss, np.where(avg_gain > 0, 100.0, 50.0))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series]:
    """Returns (macd_line, signal_line)."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def bollinger_bands(close: pd.Series, window: int = 20, n_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (lower, mid, upper)."""
    mid = sma(close, window)
    std = close.rolling(window).std()
    return mid - n_std * std, mid, mid + n_std * std


def stoch_rsi(close: pd.Series, rsi_window: int = 14, stoch_window: int = 14) -> pd.Series:
    """RSI's own value rescaled to its rolling min/max -- 0-100."""
    r = rsi(close, rsi_window)
    lo = r.rolling(stoch_window).min()
    hi = r.rolling(stoch_window).max()
    return ((r - lo) / (hi - lo).replace(0, np.nan)) * 100


def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (adx, plus_di, minus_di). Wilder's smoothing via an ewm
    approximation (alpha=1/window), same convention as `rsi` above."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index)

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_line = dx.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return adx_line, plus_di, minus_di
