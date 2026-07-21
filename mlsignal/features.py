"""Reconstructs a real subset of the live scanner's signal keys (see
`live_spx_scanner.py`'s SIGNAL_CATEGORIES, duplicated for reference in
signal-explainer/categories.py, Project #45) purely from OHLCV bars.

Scope: TECH, PATTERN, and LEVELS signals only -- the ones computable from
daily OHLCV alone. INST (order-flow/tape: block_print, flow_unusual,
vol_delta, tape_read, obv) and MARKET (vix, pcr, regime) need data feeds
this offline classifier doesn't have, so they're out of scope here, not
silently approximated. Per-signal point values within each category are an
even split of that category's real CATEGORY_WEIGHTS total (the live
scanner's exact per-signal split isn't available outside that codebase).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlsignal.indicators import adx, bollinger_bands, ema, macd, rsi, sma, stoch_rsi

GAP_THRESHOLD = 0.005
CONSEC_BARS_MIN = 3
ADX_TREND_THRESHOLD = 25

POINTS = {
    "sma20": 3.0, "sma200": 3.0, "ema9": 3.0, "ema50": 3.0, "ema_cross": 3.0,
    "rsi": 3.0, "macd": 3.0, "bb": 3.0, "stochrsi": 3.0, "adx": 3.0,  # TECH: 10 * 3.0 = 30
    "gap": 10 / 3, "consec_bars": 10 / 3, "candle": 10 / 3,  # PATTERN: 3 * 10/3 = 10
    "pdh_break": 10.0, "pdl_break": 10.0,  # LEVELS: 2 * 10.0 = 20
}
"""key -> points contributed to bull_score or bear_score when that key's
respective bull/bear column is active. Sums to 60 (TECH 30 + PATTERN 10 +
LEVELS 20) since INST (35) and MARKET (5) aren't implemented."""


def _consecutive_run(is_up: pd.Series) -> pd.Series:
    """Length of the current same-direction streak ending at each bar."""
    groups = (is_up != is_up.shift()).cumsum()
    return is_up.groupby(groups).cumcount() + 1


def build_signal_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """ohlcv: DataFrame with columns open, high, low, close, volume, indexed
    by date ascending. Returns one boolean (0/1) column per bull/bear signal
    key, same index (leading rows during indicator warmup are NaN, not
    dropped here -- callers trim via `labels.build_dataset`)."""
    o, h, l, c = ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"]

    sma20, sma200 = sma(c, 20), sma(c, 200)
    ema9, ema50 = ema(c, 9), ema(c, 50)
    rsi14 = rsi(c)
    macd_line, macd_signal = macd(c)
    bb_lower, _, bb_upper = bollinger_bands(c)
    stoch = stoch_rsi(c)
    adx_line, plus_di, minus_di = adx(h, l, c)

    prior_close = c.shift(1)
    prior_day_high = h.shift(1)
    prior_day_low = l.shift(1)

    up_day = c > c.shift(1)
    down_day = c < c.shift(1)
    up_streak = _consecutive_run(up_day).where(up_day, 0)
    down_streak = _consecutive_run(down_day).where(down_day, 0)

    bullish_engulfing = (c > o) & (c.shift(1) < o.shift(1)) & (c > o.shift(1)) & (o < c.shift(1))
    bearish_engulfing = (c < o) & (c.shift(1) > o.shift(1)) & (c < o.shift(1)) & (o > c.shift(1))

    trending = adx_line > ADX_TREND_THRESHOLD

    features = pd.DataFrame(index=ohlcv.index)
    features["sma20_bull"] = (c > sma20).astype(float)
    features["sma20_bear"] = (c < sma20).astype(float)
    features["sma200_bull"] = (c > sma200).astype(float)
    features["sma200_bear"] = (c < sma200).astype(float)
    features["ema9_bull"] = (c > ema9).astype(float)
    features["ema9_bear"] = (c < ema9).astype(float)
    features["ema50_bull"] = (c > ema50).astype(float)
    features["ema50_bear"] = (c < ema50).astype(float)
    features["ema_cross_bull"] = ((ema9 > ema50) & (ema9.shift(1) <= ema50.shift(1))).astype(float)
    features["ema_cross_bear"] = ((ema9 < ema50) & (ema9.shift(1) >= ema50.shift(1))).astype(float)
    features["rsi_bull"] = (rsi14 > 55).astype(float)
    features["rsi_bear"] = (rsi14 < 45).astype(float)
    features["macd_bull"] = (macd_line > macd_signal).astype(float)
    features["macd_bear"] = (macd_line < macd_signal).astype(float)
    features["bb_bull"] = (c <= bb_lower).astype(float)
    features["bb_bear"] = (c >= bb_upper).astype(float)
    features["stochrsi_bull"] = (stoch < 20).astype(float)
    features["stochrsi_bear"] = (stoch > 80).astype(float)
    features["adx_bull"] = (trending & (plus_di > minus_di)).astype(float)
    features["adx_bear"] = (trending & (minus_di > plus_di)).astype(float)
    features["gap_bull"] = (o > prior_close * (1 + GAP_THRESHOLD)).astype(float)
    features["gap_bear"] = (o < prior_close * (1 - GAP_THRESHOLD)).astype(float)
    features["consec_bars_bull"] = (up_streak >= CONSEC_BARS_MIN).astype(float)
    features["consec_bars_bear"] = (down_streak >= CONSEC_BARS_MIN).astype(float)
    features["candle_bull"] = bullish_engulfing.astype(float)
    features["candle_bear"] = bearish_engulfing.astype(float)
    features["pdh_break_bull"] = (c > prior_day_high).astype(float)
    features["pdl_break_bear"] = (c < prior_day_low).astype(float)

    # Warmup rows (sma200 needs 200 bars, etc.) come out as 0 from the boolean
    # casts above even though the underlying indicator was NaN -- mask those
    # rows back to NaN so callers can trim them instead of training on
    # false "not active" signals.
    warmup = sma200.isna() | adx_line.isna()
    features.loc[warmup, :] = np.nan

    return features
