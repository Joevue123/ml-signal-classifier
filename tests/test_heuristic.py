import pandas as pd
import pytest

from mlsignal.features import POINTS
from mlsignal.heuristic import predict_direction, score_row


def test_score_row_sums_active_signal_points():
    row = pd.Series({
        "sma20_bull": 1, "sma20_bear": 0,
        "ema9_bull": 1, "ema9_bear": 0,
        "rsi_bull": 0, "rsi_bear": 1,
    })
    bull_score, bear_score = score_row(row)
    assert bull_score == pytest.approx(POINTS["sma20"] + POINTS["ema9"])
    assert bear_score == pytest.approx(POINTS["rsi"])


def test_score_row_ignores_inactive_signals():
    row = pd.Series({"sma20_bull": 0, "sma20_bear": 0})
    bull_score, bear_score = score_row(row)
    assert bull_score == 0
    assert bear_score == 0


def test_predict_direction_favors_higher_score_side():
    features = pd.DataFrame({
        "sma20_bull": [1, 0], "sma20_bear": [0, 1],
        "pdh_break_bull": [1, 0], "pdl_break_bear": [0, 1],
    })
    predicted = predict_direction(features)
    assert list(predicted) == [1, 0]


def test_predict_direction_ties_go_to_zero():
    features = pd.DataFrame({"sma20_bull": [1], "sma20_bear": [0], "ema9_bull": [0], "ema9_bear": [1]})
    # sma20 points == ema9 points, one bull one bear -> exact tie
    assert POINTS["sma20"] == POINTS["ema9"]
    predicted = predict_direction(features)
    assert predicted.iloc[0] == 0
