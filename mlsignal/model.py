"""Trains a gradient-boosted classifier on the scanner's own signal features
and evaluates it against the heuristic weighted-score baseline it's meant to
test.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier


@dataclass(frozen=True)
class EvalMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    """None when the test set has only one class -- ROC AUC is undefined."""


def train_classifier(X_train: pd.DataFrame, y_train: pd.Series, **xgb_params) -> XGBClassifier:
    params = {
        "n_estimators": 200,
        "max_depth": 3,
        "learning_rate": 0.05,
        "eval_metric": "logloss",
        **xgb_params,
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model


def evaluate_predictions(y_true: pd.Series, y_pred) -> EvalMetrics:
    roc_auc = roc_auc_score(y_true, y_pred) if y_true.nunique() > 1 else None
    return EvalMetrics(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc,
    )


def evaluate_classifier(model: XGBClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> EvalMetrics:
    return evaluate_predictions(y_test, model.predict(X_test))


def compare_to_heuristic(
    y_test: pd.Series, ml_pred, heuristic_pred: pd.Series
) -> dict[str, EvalMetrics]:
    return {
        "ml_classifier": evaluate_predictions(y_test, ml_pred),
        "heuristic_baseline": evaluate_predictions(y_test, heuristic_pred.loc[y_test.index]),
    }
