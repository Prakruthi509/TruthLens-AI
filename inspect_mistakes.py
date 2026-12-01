
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from scipy.sparse import load_npz

# Load dataset
df = pd.read_csv("dataset/preprocessed_news.csv")
df = df.dropna(subset=["cleaned_content"])

X = df["cleaned_content"]
y = df["label"]

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load saved test features
X_test_tfidf = load_npz("dataset/X_test_tfidf.npz")

# Load two strongest models
models = {
    "Logistic Regression": joblib.load("dataset/logistic_model.pkl"),
    "Passive Aggressive": joblib.load("dataset/passive_aggressive_model.pkl")
}

for model_name, model in models.items():

    predictions = model.predict(X_test_tfidf)

    print("\n====================================")
    print("MODEL:", model_name)
    print("====================================")

    # Fake news incorrectly predicted as real
    fake_as_real = (y_test.to_numpy() == 0) & (predictions == 1)

    # Real news incorrectly predicted as fake
    real_as_fake = (y_test.to_numpy() == 1) & (predictions == 0)

    for title, mask in [
        ("FAKE NEWS PREDICTED AS REAL", fake_as_real),
        ("REAL NEWS PREDICTED AS FAKE", real_as_fake)
    ]:

        positions = [
            i for i, value in enumerate(mask) if value
        ]

        print("\n", title)
        print("Total mistakes:", len(positions))

        for i in positions[:5]:

            original_text = df.loc[
                X_test.index[i], "content"
            ]

            print("\nArticle:")
            print(str(original_text)[:500])
            print("------------------------------------")

print("\nMISTAKE INSPECTION COMPLETED!")
