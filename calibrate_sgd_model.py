
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss
)

# Load existing training and testing data
X_train = load_npz("dataset/X_train_tfidf.npz")
X_test = load_npz("dataset/X_test_tfidf.npz")

y_train = np.load("dataset/y_train.npy")
y_test = np.load("dataset/y_test.npy")

# Create the SGD classifier
base_model = SGDClassifier(
    loss="hinge",
    penalty=None,
    learning_rate="pa1",
    eta0=1.0,
    max_iter=1000,
    random_state=42,
    tol=1e-3
)

# Calibrate using cross-validation on training data only
print("Calibrating SGD model using 5-fold cross-validation...")

calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=5
)

calibrated_model.fit(X_train, y_train)

# Evaluate on untouched test data
predictions = calibrated_model.predict(X_test)
probabilities = calibrated_model.predict_proba(X_test)

real_probabilities = probabilities[:, 1]

print("\n========== CALIBRATED SGD RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("Log Loss:", round(log_loss(y_test, probabilities), 4))

print(
    "Brier Score:",
    round(brier_score_loss(y_test, real_probabilities), 4)
)

# Calibration analysis
actual_rate, predicted_rate = calibration_curve(
    y_test,
    real_probabilities,
    n_bins=10,
    strategy="uniform"
)

print("\n========== CALIBRATION ANALYSIS ==========")

for i, (predicted, actual) in enumerate(
    zip(predicted_rate, actual_rate), start=1
):
    print(
        f"Group {i}: "
        f"Predicted = {predicted * 100:.2f}% | "
        f"Actual = {actual * 100:.2f}%"
    )

# Save calibrated model
joblib.dump(
    calibrated_model,
    "dataset/calibrated_sgd_model.pkl"
)

print("\nCalibrated SGD model saved successfully!")
