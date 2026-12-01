
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("dataset/preprocessed_news.csv")
df = df.dropna(subset=["title", "text", "cleaned_content"]).copy()

# Prepare text cleaning
stop_words = set(stopwords.words("english"))
stop_words.difference_update({"no", "nor", "not"})
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

print("Preparing title and article text...")

df["clean_title"] = df["title"].apply(clean_text)
df["clean_article"] = df["text"].apply(clean_text)

y = df["label"]

# Use the same 80:20 split for all three experiments
train_idx, test_idx = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=y
)

experiments = {
    "TITLE ONLY": "clean_title",
    "ARTICLE ONLY": "clean_article",
    "TITLE + ARTICLE": "cleaned_content"
}

print("\n========== INPUT TYPE COMPARISON ==========")

for experiment_name, column in experiments.items():

    print(f"\nTraining: {experiment_name}")

    X_train = df.loc[train_idx, column]
    X_test = df.loc[test_idx, column]

    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = PassiveAggressiveClassifier(
        max_iter=1000,
        random_state=42,
        tol=1e-3
    )

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)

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

print("\nALL THREE EXPERIMENTS COMPLETED!")
