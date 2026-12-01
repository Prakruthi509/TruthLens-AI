
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load training and testing data
X_train = load_npz("dataset/X_train_tfidf.npz")
X_test = load_npz("dataset/X_test_tfidf.npz")

y_train = np.load("dataset/y_train.npy")
y_test = np.load("dataset/y_test.npy")

print("Data loaded successfully!")

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("-------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Fake News", "Real News"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(
    model,
    "dataset/random_forest_model.pkl"
)

print("\nRandom Forest model saved successfully!")
