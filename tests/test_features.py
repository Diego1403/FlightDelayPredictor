from data.features import get_feature_columns


def test_returns_two_non_empty_lists():
    cat_cols, num_cols = get_feature_columns()
    assert isinstance(cat_cols, list)
    assert isinstance(num_cols, list)
    assert len(cat_cols) > 0
    assert len(num_cols) > 0


def test_no_duplicates():
    cat_cols, num_cols = get_feature_columns()
    assert len(cat_cols) == len(set(cat_cols))
    assert len(num_cols) == len(set(num_cols))


def test_expected_columns_present():
    cat_cols, num_cols = get_feature_columns()
    assert 'Month' in cat_cols
    assert 'Aircraft_Age' in cat_cols
    assert 'Distance' in num_cols
    assert 'Prior_Block_Avg_Delay' in num_cols


def test_label_and_tail_excluded():
    cat_cols, num_cols = get_feature_columns()
    all_cols = cat_cols + num_cols
    assert 'DepDel15' not in all_cols
    assert 'Tail_Number' not in all_cols
