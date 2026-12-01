
import pandas as pd

df = pd.read_csv("dataset/cleaned_news.csv")

df["word_count"] = df["content"].fillna("").apply(
    lambda text: len(str(text).split())
)

print("\n========== DATASET ANALYSIS ==========")

print("\nOverall label distribution:")
print(df["label"].value_counts())

print("\nAverage article length by label:")
print(df.groupby("label")["word_count"].mean())

print("\nMedian article length by label:")
print(df.groupby("label")["word_count"].median())

print("\nArticle length statistics:")
print(df.groupby("label")["word_count"].describe())

print("\nPublisher/source-like words in sample articles:")
print(df["content"].head(10).to_string(index=False))

print("\nANALYSIS COMPLETED!")
