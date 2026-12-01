
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the preprocessed dataset
df = pd.read_csv("dataset/preprocessed_news.csv")
df = df.dropna(subset=["title", "text", "cleaned_content"]).copy()

y = df["label"]

# Use the same 80:20 split
train_idx, test_idx = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Use title + article together
X_train = df.loc[train_idx, "cleaned_content"]
X_test = df.loc[test_idx, "cleaned_content"]

y_train = y.loc[train_idx]
y_test = y.loc[test_idx]

print("Preparing TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train the replacement classifier
model = SGDClassifier(
    loss="hinge",
    penalty=None,
    learning_rate="pa1",
    eta0=1.0,
    max_iter=1000,
    random_state=42,
    tol=1e-3
)

print("\nTraining SGD Classifier...")
model.fit(X_train_tfidf, y_train)

# Evaluate the model
predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\n========== SGD MODEL RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Fake News", "Real News"]
    )
)

print("\nSGD CLASSIFIER EXPERIMENT COMPLETED!")
