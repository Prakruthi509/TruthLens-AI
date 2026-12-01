import pandas as pd
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load preprocessed dataset
df = pd.read_csv("dataset/preprocessed_news.csv")

# Apply exactly the same filtering used during data preparation
df = df.dropna(subset=["cleaned_content"])

X = df["cleaned_content"]
y = df["label"]

# Recreate the original stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load saved test matrix and labels
X_test_tfidf = load_npz("dataset/X_test_tfidf.npz")
saved_y_test = np.load("dataset/y_test.npy")

# Verify that the test articles and labels match
assert np.array_equal(y_test.to_numpy(), saved_y_test), (
    "ERROR: Test labels do not match the saved test set!"
)

assert X_test_tfidf.shape[0] == len(X_test), (
    "ERROR: Test article count does not match TF-IDF matrix!"
)

print("\n========== TEST DATA VERIFIED ==========")
print("Test articles:", len(X_test))
print("TF-IDF matrix:", X_test_tfidf.shape)

# Calculate article lengths
word_counts = X_test.apply(lambda text: len(text.split()))

groups = {
    "Short text (under 50 words)": word_counts < 50,
    "Medium text (50-199 words)": (
        (word_counts >= 50) & (word_counts < 200)
    ),
    "Long text (200+ words)": word_counts >= 200
}

# Models to compare
models = {
    "Calibrated SGD": "dataset/calibrated_sgd_model.pkl",
    "SGD Classifier": "dataset/sgd_model.pkl",
    "Logistic Regression": "dataset/logistic_model.pkl",
    "Naive Bayes": "dataset/naive_bayes_model.pkl",
    "Passive Aggressive": "dataset/passive_aggressive_model.pkl",
    "Random Forest": "dataset/random_forest_model.pkl"
}

print("\n========== PERFORMANCE BY NEWS LENGTH ==========")

for model_name, model_path in models.items():

    model = joblib.load(model_path)

    print(f"\n\nMODEL: {model_name}")
    print("----------------------------------------")

    for group_name, mask in groups.items():

        positions = np.flatnonzero(mask.to_numpy())

        if len(positions) == 0:
            continue

        X_group = X_test_tfidf[positions]
        y_group = saved_y_test[positions]

        predictions = model.predict(X_group)

        accuracy = accuracy_score(y_group, predictions)

        print(f"\n{group_name}")
        print("Number of articles:", len(positions))
        print("Accuracy:", round(accuracy * 100, 2), "%")

        print(classification_report(
            y_group,
            predictions,
            labels=[0, 1],
            target_names=["Fake News", "Real News"],
            zero_division=0
        ))

print("\n========== ANALYSIS COMPLETED ==========")