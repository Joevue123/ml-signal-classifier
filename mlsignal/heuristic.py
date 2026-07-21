"""Reconstructs the live scanner's own hand-tuned weighted-score direction
call from a feature row -- the baseline the ML classifier (model.py) is
benchmarked against. This *is* the heuristic Project #17 exists to test
against a learned model, not a simplification of it.
"""
from __future__ import annotations

import pandas as pd

from mlsignal.features import POINTS


def _canonical_key(column: str) -> str:
    """'sma20_bull' -> 'sma20', 'pdh_break_bull' -> 'pdh_break'."""
    for suffix in ("_bull", "_bear"):
        if column.endswith(suffix):
            return column[: -len(suffix)]
    return column


def score_row(row: pd.Series) -> tuple[float, float]:
    """(bull_score, bear_score) for one row of build_signal_features output."""
    bull_score = sum(
        POINTS[_canonical_key(col)] for col in row.index if col.endswith("_bull") and row[col]
    )
    bear_score = sum(
        POINTS[_canonical_key(col)] for col in row.index if col.endswith("_bear") and row[col]
    )
    return bull_score, bear_score


def predict_direction(features: pd.DataFrame) -> pd.Series:
    """1 (predicted up) if bull_score > bear_score, else 0 -- ties go to 0,
    same as a heuristic that requires bulls to actually outweigh bears
    rather than merely tie them."""
    bull_scores = pd.Series(0.0, index=features.index)
    bear_scores = pd.Series(0.0, index=features.index)

    for col in features.columns:
        key = _canonical_key(col)
        points = POINTS[key] * features[col].fillna(0)
        if col.endswith("_bull"):
            bull_scores += points
        elif col.endswith("_bear"):
            bear_scores += points

    return (bull_scores > bear_scores).astype(int)
