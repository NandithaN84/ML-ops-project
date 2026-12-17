"""
Train an Iris classification model and save it using joblib.
Run: python train_model.py
"""
from pathlib import Path
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

artifact = {
    "model": model,
    "feature_names": iris.feature_names,
    "target_names": iris.target_names.tolist(),
    "accuracy": accuracy,
}
model_path = MODEL_DIR / "iris_model.joblib"
joblib.dump(artifact, model_path)

print("MODEL TRAINING COMPLETED")
print(f"Model saved to: {model_path}")
print(f"Test accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print("\nClassification report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))

# Save the test data for the monitoring experiment.
joblib.dump(
    {"X_test": X_test, "y_test": y_test},
    MODEL_DIR / "test_data.joblib"
)
