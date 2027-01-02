
import os

from src.neuralforge.data import load_dataset
from src.neuralforge.preprocessing import (
    handle_missing_values,
    split_features_target
)
from src.neuralforge.models import train_model, save_model
from src.neuralforge.evaluation import evaluate_model


def run_pipeline(file_path, target_column):

    # Step 1: Load dataset
    data = load_dataset(file_path)

    if data is None:
        return

    # Step 2: Clean dataset
    data = handle_missing_values(data)

    # Step 3: Separate features and target
    X, y = split_features_target(data, target_column)

    # Remove identifier column if present
    if "student_id" in X.columns:
        X = X.drop(columns=["student_id"])

    # Step 4: Train model
    model, X_test, y_test = train_model(X, y)

    # Step 5: Save model
    os.makedirs("models", exist_ok=True)
    save_model(model)

    # Step 6: Evaluate model
    results = evaluate_model(model, X_test, y_test)

    print("\nNEURALFORGE MODEL RESULTS")
    print("-------------------------")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    return model


if __name__ == "__main__":
    run_pipeline("data/raw/sample.csv", "score")
