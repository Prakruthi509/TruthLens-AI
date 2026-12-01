
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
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

print("Training data loaded successfully!")

# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train the model
print("\nTraining Logistic Regression model...")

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

# Save trained model
joblib.dump(model, "dataset/logistic_model.pkl")

print("\nModel saved successfully!")
