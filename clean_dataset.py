
import pandas as pd

# Load original dataset
df = pd.read_csv("dataset/WELFake_Dataset.csv")

print("Original dataset shape:", df.shape)

# Remove unnecessary index column
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Remove rows where article text or label is missing
df = df.dropna(subset=["text", "label"])

# Replace missing titles with empty strings
df["title"] = df["title"].fillna("")

# Remove whitespace-only article bodies
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]

# Count words in article body
df["body_words"] = df["text"].str.split().str.len()

# Remove extremely short article bodies (10 words or fewer)
df = df[df["body_words"] > 10]

# Remove exact duplicate title and article combinations
df = df.drop_duplicates(subset=["title", "text"])

# Combine title and article
df["content"] = df["title"] + " " + df["text"]

# Remove temporary word-count column
df = df.drop(columns=["body_words"])

# Save cleaned dataset
df.to_csv("dataset/cleaned_news.csv", index=False)

print("\nCLEANING COMPLETED!")
print("Cleaned dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nCleaned dataset saved successfully!")
