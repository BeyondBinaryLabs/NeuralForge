
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

def train_model(X, y):
    """Train a Linear Regression model."""

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, X_test, y_test


def make_predictions(model, X_test):
    """Generate predictions using the trained model."""

    predictions = model.predict(X_test)

    return predictions


def save_model(model, file_path="models/student_score_model.pkl"):
    """Save the trained model."""
    joblib.dump(model, file_path)
    print(f"Model saved successfully at {file_path}")


def load_model(file_path="models/student_score_model.pkl"):
    """Load a previously saved model."""
    return joblib.load(file_path)
