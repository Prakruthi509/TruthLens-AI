
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load existing TF-IDF data
X_train = load_npz("dataset/X_train_tfidf.npz")
X_test = load_npz("dataset/X_test_tfidf.npz")

y_train = np.load("dataset/y_train.npy")
y_test = np.load("dataset/y_test.npy")

print("Training and testing data loaded!")

# Create SGD model
model = SGDClassifier(
    loss="hinge",
    penalty=None,
    learning_rate="pa1",
    eta0=1.0,
    max_iter=1000,
    random_state=42,
    tol=1e-3
)

print("\nTraining SGD model...")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== FINAL SGD MODEL ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Fake News", "Real News"]
    )
)

# Save the trained model
joblib.dump(model, "dataset/sgd_model.pkl")

print("\nSGD model saved successfully!")
print("File: dataset/sgd_model.pkl")
