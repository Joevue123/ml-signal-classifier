import numpy as np
import pandas as pd
import pytest

from mlsignal.model import compare_to_heuristic, evaluate_classifier, evaluate_predictions, train_classifier


def _perfectly_separable_dataset(n=200, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.integers(0, 2, size=n)
    X = pd.DataFrame({"signal": f, "noise": rng.normal(size=n)})
    y = pd.Series(f)
    return X, y


def test_train_classifier_learns_a_perfectly_predictive_feature():
    X_train, y_train = _perfectly_separable_dataset(seed=1)
    X_test, y_test = _perfectly_separable_dataset(seed=2)

    model = train_classifier(X_train, y_train)
    metrics = evaluate_classifier(model, X_test, y_test)

    assert metrics.accuracy > 0.95
    assert metrics.roc_auc > 0.95


def test_evaluate_predictions_roc_auc_none_for_single_class_truth():
    y_true = pd.Series([1, 1, 1, 1])
    y_pred = [1, 1, 0, 1]
    metrics = evaluate_predictions(y_true, y_pred)
    assert metrics.roc_auc is None
    assert metrics.accuracy == pytest.approx(0.75)


def test_compare_to_heuristic_returns_both_baselines():
    X_train, y_train = _perfectly_separable_dataset(seed=3)
    X_test, y_test = _perfectly_separable_dataset(seed=4)
    model = train_classifier(X_train, y_train)

    ml_pred = model.predict(X_test)
    heuristic_pred = pd.Series(1 - y_test.values, index=y_test.index)  # deliberately wrong baseline

    comparison = compare_to_heuristic(y_test, ml_pred, heuristic_pred)

    assert set(comparison.keys()) == {"ml_classifier", "heuristic_baseline"}
    assert comparison["ml_classifier"].accuracy > comparison["heuristic_baseline"].accuracy
