import pandas as pd

from ml_algorithms.xgboost_trainer import _encode_frames


def test_encoding_fitted_on_train_only():
    train = pd.DataFrame({"c": ["a", "b", "a"]})
    val = pd.DataFrame({"c": ["b"]})
    test = pd.DataFrame({"c": ["a"]})
    (tr, va, te), maps = _encode_frames(train, val, test, ["c"])
    assert maps == {"c": {"a": 0, "b": 1}}
    assert tr["c"].tolist() == [0, 1, 0]
    assert va["c"].tolist() == [1]
    assert te["c"].tolist() == [0]


def test_unseen_categories_map_to_minus_one():
    train = pd.DataFrame({"c": ["a", "b"]})
    val = pd.DataFrame({"c": ["zzz"]})
    test = pd.DataFrame({"c": ["b", "unseen"]})
    (tr, va, te), _ = _encode_frames(train, val, test, ["c"])
    assert va["c"].tolist() == [-1]
    assert te["c"].tolist() == [1, -1]


def test_original_frames_not_mutated():
    train = pd.DataFrame({"c": ["a"]})
    val = pd.DataFrame({"c": ["a"]})
    test = pd.DataFrame({"c": ["a"]})
    _encode_frames(train, val, test, ["c"])
    assert train["c"].tolist() == ["a"]
