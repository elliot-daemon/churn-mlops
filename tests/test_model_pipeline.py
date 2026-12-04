import pandas as pd

from model_pipeline import prepare_data


def test_prepare_data_split_and_no_missing_values():
    X_train, X_test, y_train, y_test = prepare_data()
    assert len(X_train) + len(X_test) == 7043
    assert len(X_test) > 0.19 * 7043
    assert X_train.isna().sum().sum() == 0
    assert set(y_train.unique()) == {0, 1}
    assert isinstance(X_train, pd.DataFrame)
