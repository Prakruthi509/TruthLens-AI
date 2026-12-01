import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import log_loss, brier_score_loss

# Load calibrated SGD model
model = joblib.load("dataset/calibrated_sgd_model.pkl")

# Load test data
X_test = load_npz("dataset/X_test_tfidf.npz")
y_test = np.load("dataset/y_test.npy")

# Predict classes and probabilities
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

# Confidence of the predicted class
class_indices = [
    list(model.classes_).index(prediction)
    for prediction in predictions
]

confidence = probabilities[np.arange(len(predictions)), class_indices]

correct = predictions == y_test

print("\n========== CALIBRATED SGD CONFIDENCE ANALYSIS ==========")

print("Total test articles:", len(y_test))
print("Correct predictions:", np.sum(correct))
print("Incorrect predictions:", np.sum(~correct))

print("\nLog Loss:", round(log_loss(y_test, probabilities), 4))

real_index = list(model.classes_).index(1)

print(
    "Brier Score:",
    round(brier_score_loss(y_test, probabilities[:, real_index]), 4)
)

# Confidence group analysis
print("\n========== CONFIDENCE GROUP ANALYSIS ==========")

for threshold in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:

    mask = confidence >= threshold

    if np.sum(mask) == 0:
        continue

    group_accuracy = accuracy = np.mean(correct[mask]) * 100

    print(f"\nConfidence >= {threshold * 100:.0f}%")
    print("Number of predictions:", np.sum(mask))
    print("Accuracy within group:", round(group_accuracy, 2), "%")
    print(
        "Incorrect predictions:",
        np.sum(~correct[mask])
    )

# High-confidence mistakes
high_confidence_mistakes = np.where(
    (~correct) & (confidence >= 0.90)
)[0]

print("\n========== HIGH-CONFIDENCE MISTAKES ==========")
print("Mistakes with confidence >= 90%:", len(high_confidence_mistakes))

print("\nFirst 10 high-confidence mistakes:")

for i in high_confidence_mistakes[:10]:

    actual = "FAKE" if y_test[i] == 0 else "REAL"
    predicted = "FAKE" if predictions[i] == 0 else "REAL"

    print("\nActual:", actual)
    print("Predicted:", predicted)
    print("Confidence:", round(confidence[i] * 100, 2), "%")

print("\nCONFIDENCE ANALYSIS COMPLETED!")