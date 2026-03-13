import numpy as np
import pytest
from ml_algorithms.threshold import _sweep_thresholds, find_best_threshold_pandas


def test_sweep_perfect_predictions():
    """With perfect separation, best threshold should yield F-beta = 1.0."""
    data_map = {
        0.9: {0: 0, 1: 10},
        0.1: {0: 10, 1: 0},
    }
    best_thr, best_fbeta = _sweep_thresholds(data_map, total_positives=10, beta=0.3)
    assert best_thr == 0.9
    assert best_fbeta == pytest.approx(1.0, abs=1e-6)


def test_sweep_single_bin():
    """Single bin: everything predicted at one threshold."""
    data_map = {0.5: {0: 5, 1: 5}}
    best_thr, best_fbeta = _sweep_thresholds(data_map, total_positives=5, beta=0.3)
    assert best_thr == 0.5
    assert best_fbeta > 0


def test_sweep_empty_data():
    """Empty data_map should return defaults."""
    best_thr, best_fbeta = _sweep_thresholds({}, total_positives=0, beta=0.3)
    assert best_thr == 0.5
    assert best_fbeta == 0.0


def test_find_best_threshold_pandas():
    """Test with numpy arrays."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    best_thr, best_fbeta = find_best_threshold_pandas(y_true, y_probs, beta=0.3)
    assert 0.0 <= best_thr <= 1.0
    assert best_fbeta > 0


def test_low_beta_higher_threshold():
    """Lower beta (precision-focused) should produce >= threshold than higher beta."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 0, 1, 0])
    y_probs = np.array([0.1, 0.2, 0.35, 0.4, 0.5, 0.6, 0.7, 0.45, 0.8, 0.3])

    thr_low, _ = find_best_threshold_pandas(y_true, y_probs, beta=0.1)
    thr_high, _ = find_best_threshold_pandas(y_true, y_probs, beta=2.0)
    assert thr_low >= thr_high
