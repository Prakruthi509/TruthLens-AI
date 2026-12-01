
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Load preprocessed dataset
df = pd.read_csv("dataset/preprocessed_news.csv")

# Remove any empty processed articles
df = df.dropna(subset=["cleaned_content"])

# Separate input text and target labels
X = df["cleaned_content"]
y = df["label"]

print("Total articles:", len(df))
print("\nLabel distribution:")
print(y.value_counts())

# Split dataset: 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining articles:", len(X_train))
print("Testing articles:", len(X_test))

# Initialize TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

# Learn vocabulary from training data only
X_train_tfidf = tfidf.fit_transform(X_train)

# Convert testing data using the same vocabulary
X_test_tfidf = tfidf.transform(X_test)

# Save TF-IDF matrices
save_npz("dataset/X_train_tfidf.npz", X_train_tfidf)
save_npz("dataset/X_test_tfidf.npz", X_test_tfidf)

# Save labels
np.save("dataset/y_train.npy", y_train.to_numpy())
np.save("dataset/y_test.npy", y_test.to_numpy())

# Save the trained TF-IDF vectorizer
joblib.dump(tfidf, "dataset/tfidf_vectorizer.pkl")

print("\nTF-IDF COMPLETED SUCCESSFULLY!")
print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)
print("Number of vocabulary features:", len(tfidf.vocabulary_))
