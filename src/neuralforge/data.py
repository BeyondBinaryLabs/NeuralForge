
import pandas as pd


def load_dataset(file_path):
    """Load a CSV dataset."""
    try:
        data = pd.read_csv(file_path)
        return data
    except FileNotFoundError:
        print("Error: Dataset file not found.")
        return None


def inspect_dataset(data):
    """Display basic information about a dataset."""
    if data is None:
        return

    print("\nDataset Preview:")
    print(data.head())

    print("\nDataset Shape:")
    print(data.shape)

    print("\nColumn Information:")
    data.info()

    print("\nMissing Values:")
    print(data.isnull().sum())

    print("\nStatistical Summary:")
    print(data.describe())
