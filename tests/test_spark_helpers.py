from ml_algorithms._spark_helpers import sample_param_grid


PARAM_SPACE = {"a": [1, 2, 3], "b": ["x", "y"]}  # grid size 6


def test_no_duplicate_combinations():
    sampled = sample_param_grid(PARAM_SPACE, n_trials=6)
    as_tuples = [tuple(sorted(p.items())) for p in sampled]
    assert len(as_tuples) == len(set(as_tuples)) == 6


def test_respects_n_trials():
    assert len(sample_param_grid(PARAM_SPACE, n_trials=4)) == 4


def test_n_trials_larger_than_grid_returns_whole_grid():
    assert len(sample_param_grid(PARAM_SPACE, n_trials=50)) == 6


def test_deterministic_for_same_seed():
    assert sample_param_grid(PARAM_SPACE, 4, seed=7) == sample_param_grid(PARAM_SPACE, 4, seed=7)
