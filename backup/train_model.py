
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("dataset_checked.csv")

# Select input features and target label
features = [
    "EAR",
    "MAR",
    "eye_closed_duration",
    "mouth_open_duration"
]

X = df[features]
y = df["label"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create and train Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

print("\n===== MODEL RESULTS =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Confusion Matrix (labels: alert, drowsy):")
print(confusion_matrix(y_test, y_pred, labels=["alert", "drowsy"]))

# Save model
joblib.dump(model, "models/drowsiness_model.pkl")

print("\nModel saved to models/drowsiness_model.pkl")
