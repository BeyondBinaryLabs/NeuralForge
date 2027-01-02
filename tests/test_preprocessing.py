
import pandas as pd

from src.neuralforge.preprocessing import (
    remove_duplicates,
    handle_missing_values,
    split_features_target
)


def test_remove_duplicates():
    data = pd.DataFrame({
        "hours": [2, 4, 4],
        "score": [55, 65, 65]
    })

    result = remove_duplicates(data)

    assert len(result) == 2


def test_handle_missing_values():
    data = pd.DataFrame({
        "hours": [2, None, 6]
    })

    result = handle_missing_values(data)

    assert result["hours"].isnull().sum() == 0


def test_split_features_target():
    data = pd.DataFrame({
        "hours": [2, 4, 6],
        "score": [55, 65, 85]
    })

    X, y = split_features_target(data, "score")

    assert "score" not in X.columns
    assert y.name == "score"
