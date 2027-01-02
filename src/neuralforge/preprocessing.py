
import pandas as pd


def remove_duplicates(data):
    """Remove duplicate rows from the dataset."""
    return data.drop_duplicates().copy()



def handle_missing_values(data):
    """Fill missing values and remove resulting duplicates."""
    data = data.copy()

    for column in data.columns:
        if data[column].isnull().any():

            if pd.api.types.is_numeric_dtype(data[column]):
                data[column] = data[column].fillna(
                    data[column].median()
                )
            else:
                data[column] = data[column].fillna(
                    data[column].mode()[0]
                )

    return data.drop_duplicates().copy()



def split_features_target(data, target_column):
    """Separate input features and target variable."""
    X = data.drop(columns=[target_column])
    y = data[target_column]

    return X, y
