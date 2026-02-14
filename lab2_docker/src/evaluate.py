from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

def evaluate_model():
    model_path = "models/wine_model.pkl"

    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file not found. Please run train.py first.")

    # Load dataset
    data = load_wine()
    X, y = data.data, data.target

    # Split dataset (same split logic as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Load trained model
    model = joblib.load(model_path)

    # Predict
    predictions = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nEvaluation Accuracy: {accuracy:.4f}\n")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))


if __name__ == "__main__":
    evaluate_model()