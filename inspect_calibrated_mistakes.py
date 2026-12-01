import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("dataset/preprocessed_news.csv")
df = df.dropna(subset=["cleaned_content"]).copy()

X = df["cleaned_content"]
y = df["label"]

# Recreate the original test split
_, test_idx = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load model and saved test data
model = joblib.load("dataset/calibrated_sgd_model.pkl")
X_test = load_npz("dataset/X_test_tfidf.npz")
y_test = np.load("dataset/y_test.npy")

# Predictions and probabilities
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

print("\n========== CALIBRATED SGD MISTAKES ==========")

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

wrong_positions = np.where(predictions != y_test)[0]

print("\nTotal incorrect predictions:", len(wrong_positions))

# Show first 10 incorrect predictions
for position in wrong_positions[:10]:

    actual = y_test[position]
    predicted = predictions[position]

    actual_label = "FAKE" if actual == 0 else "REAL"
    predicted_label = "FAKE" if predicted == 0 else "REAL"

    class_index = list(model.classes_).index(predicted)
    confidence = probabilities[position][class_index] * 100

    original_index = test_idx[position]

    print("\n-----------------------------------")
    print("Actual:", actual_label)
    print("Predicted:", predicted_label)
    print("Estimated confidence:", round(confidence, 2), "%")

    print("Article:")
    print(X.loc[original_index][:700])

print("\nMISTAKE ANALYSIS COMPLETED!")