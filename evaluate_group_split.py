
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD ORIGINAL DATASET
# ==========================================

df = pd.read_csv("dataset/WELFake_Dataset.csv")

df = df.dropna(subset=["text", "label"])
df["title"] = df["title"].fillna("")
df["text"] = df["text"].astype(str).str.strip()

df = df[df["text"].str.split().str.len() > 10]

df = df.drop_duplicates(
    subset=["title", "text"]
).copy()

df["content"] = (
    df["title"] + " " + df["text"]
).str.strip()

df = df.reset_index(drop=True)

print("Total articles:", len(df))

# ==========================================
# 2. PREPROCESS ARTICLES
# ==========================================

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english"))

# Preserve negations
stop_words -= {"no", "nor", "not"}

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

df["cleaned_content"] = df["content"].apply(
    preprocess_text
)

df = df[
    df["cleaned_content"].str.strip() != ""
].reset_index(drop=True)

# ==========================================
# 3. ASSIGN APPROXIMATE TOPICS
# ==========================================

topics = {
    "Politics": [
        "trump", "clinton", "president", "election",
        "congress", "senate", "republican", "democrat",
        "government", "minister", "political"
    ],
    "International Affairs": [
        "india", "china", "russia", "syria", "iran",
        "israel", "britain", "canada", "germany",
        "france", "international", "foreign"
    ],
    "Crime and Law": [
        "police", "court", "judge", "crime", "arrest",
        "murder", "investigation", "law", "fbi", "doj"
    ],
    "Entertainment": [
        "movie", "actor", "actress", "hollywood",
        "music", "celebrity", "film", "singer"
    ],
    "Business and Economy": [
        "economy", "business", "market", "bank",
        "trade", "jobs", "company", "tax", "money"
    ],
    "Health and Science": [
        "health", "medical", "doctor", "vaccine",
        "scientist", "science", "research", "disease"
    ]
}

def assign_topic(title):
    title = str(title).lower()

    for topic, keywords in topics.items():
        if any(keyword in title for keyword in keywords):
            return topic

    return "Other"

df["topic"] = df["title"].apply(assign_topic)

# ==========================================
# 4. DUPLICATE-AWARE SPLIT
# ==========================================

X = df["cleaned_content"]
y = df["label"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=X)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

test_topics = df["topic"].iloc[test_idx]

print("\n========== GROUP SPLIT ==========")
print("Training articles:", len(X_train))
print("Testing articles:", len(X_test))

print(
    "Duplicate text overlap:",
    len(set(X_train).intersection(set(X_test)))
)

# ==========================================
# 5. TF-IDF
# ==========================================

tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ==========================================
# 6. TRAIN MODEL
# ==========================================

model = SGDClassifier(
    loss="hinge",
    penalty=None,
    learning_rate="pa1",
    eta0=1.0,
    max_iter=1000,
    random_state=42,
    tol=1e-3
)

print("\nTraining model...")
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)

# ==========================================
# 7. OVERALL EVALUATION
# ==========================================

print("\n========== GROUP-AWARE MODEL RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Fake", "Real"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# ==========================================
# 8. TOPIC-WISE EVALUATION
# ==========================================

results = pd.DataFrame({
    "topic": test_topics.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": predictions
})

print("\n========== ACCURACY BY TOPIC ==========")

for topic, group in results.groupby("topic"):

    accuracy = accuracy_score(
        group["actual"],
        group["predicted"]
    ) * 100

    print(
        f"{topic}: {accuracy:.2f}% "
        f"({len(group)} articles)"
    )

print("\n========== TOPIC-WISE LABEL DISTRIBUTION ==========")

print(
    pd.crosstab(
        results["topic"],
        results["actual"],
        rownames=["Topic"],
        colnames=["Actual label"]
    )
)

print("\nTOPIC-WISE EVALUATION COMPLETED!")
