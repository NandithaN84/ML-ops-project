"""
Compare model performance on original test data and simulated new data.
Run: python monitor_model.py
A retraining recommendation is generated if new-data accuracy is below 90%
or falls more than 5 percentage points below original accuracy.
"""
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
artifact = joblib.load(MODEL_DIR / "iris_model.joblib")
test_data = joblib.load(MODEL_DIR / "test_data.joblib")

model = artifact["model"]
X_test, y_test = test_data["X_test"], test_data["y_test"]

original_accuracy = accuracy_score(y_test, model.predict(X_test))

# Simulate new incoming data with shifted measurements.
# Labels are retained only to measure performance in this classroom experiment.
rng = np.random.default_rng(7)
X_new = X_test + rng.normal(loc=0.0, scale=0.9, size=X_test.shape)
y_new = y_test.copy()
new_accuracy = accuracy_score(y_new, model.predict(X_new))

print("MODEL MONITORING REPORT")
print("-----------------------")
print(f"Original test-data accuracy : {original_accuracy:.2%}")
print(f"New simulated-data accuracy : {new_accuracy:.2%}")

drop = original_accuracy - new_accuracy
print(f"Accuracy change             : {drop * 100:.2f} percentage points")

if new_accuracy < 0.90 or drop > 0.05:
    print("\nSTATUS: RETRAINING RECOMMENDED")
    print("Reason: New-data accuracy is below the selected performance limit.")
    iris = load_iris()
    retrained_model = RandomForestClassifier(n_estimators=100, random_state=42)
    retrained_model.fit(iris.data, iris.target)
    artifact["model"] = retrained_model
    artifact["accuracy"] = accuracy_score(iris.target, retrained_model.predict(iris.data))
    joblib.dump(artifact, MODEL_DIR / "iris_model_retrained.joblib")
    print("A retrained model was saved as iris_model_retrained.joblib.")
else:
    print("\nSTATUS: MODEL IS ACCEPTABLE")
    print("No retraining is required based on the selected limits.")
