
import joblib
import numpy as np
from scipy.sparse import load_npz

# Load calibrated SGD model
model = joblib.load("dataset/calibrated_sgd_model.pkl")

# Load test data and actual labels
X_test = load_npz("dataset/X_test_tfidf.npz")
y_test = np.load("dataset/y_test.npy")

# Predict first 5 articles
predictions = model.predict(X_test[:5])
probabilities = model.predict_proba(X_test[:5])

print("\n========== CALIBRATED SGD TEST ==========")

for i, prediction in enumerate(predictions):

    result = "FAKE NEWS" if prediction == 0 else "REAL NEWS"
    actual = "FAKE NEWS" if y_test[i] == 0 else "REAL NEWS"

    class_index = list(model.classes_).index(prediction)
    confidence = probabilities[i][class_index] * 100

    print(f"\nArticle {i + 1}")
    print(f"Predicted: {result}")
    print(f"Actual: {actual}")
    print(f"Estimated confidence: {confidence:.2f}%")
    print(f"Correct: {'Yes' if prediction == y_test[i] else 'No'}")

print("\nPrediction testing completed!")
