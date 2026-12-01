
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.calibration import calibration_curve

model = joblib.load("dataset/logistic_model.pkl")

X_test = load_npz("dataset/X_test_tfidf.npz")
y_test = np.load("dataset/y_test.npy")

probabilities = model.predict_proba(X_test)[:, 1]

# Divide predictions into 10 probability groups
actual_rate, predicted_rate = calibration_curve(
    y_test,
    probabilities,
    n_bins=10,
    strategy="uniform"
)

print("\n========== CALIBRATION ANALYSIS ==========")

for i, (predicted, actual) in enumerate(
    zip(predicted_rate, actual_rate), start=1
):
    print(
        f"Group {i}: "
        f"Average predicted probability = {predicted * 100:.2f}% | "
        f"Actual real-news rate = {actual * 100:.2f}%"
    )

print("\nCalibration analysis completed!")
