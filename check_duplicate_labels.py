
import pandas as pd

df = pd.read_csv("dataset/WELFake_Dataset.csv")

# Apply the same initial cleaning
df = df.dropna(subset=["text"])
df["title"] = df["title"].fillna("")

# Find duplicate articles
duplicate_mask = df.duplicated(
    subset=["title", "text"],
    keep=False
)

duplicates = df[duplicate_mask]

# Find identical articles having different labels
label_counts = df.groupby(
    ["title", "text"]
)["label"].nunique()

conflicting_articles = label_counts[label_counts > 1]

print("\n========== DUPLICATE ANALYSIS ==========")

print("Rows after removing missing text:", len(df))

print("Rows belonging to duplicate groups:", len(duplicates))

print("Duplicate rows removed by cleaning:",
      df.duplicated(subset=["title", "text"]).sum())

print("Unique duplicate articles with conflicting labels:",
      len(conflicting_articles))

if len(conflicting_articles) > 0:

    print("\nExamples of conflicting labels:")

    for title, text in conflicting_articles.index[:5]:

        matching_rows = df[
            (df["title"] == title) &
            (df["text"] == text)
        ]

        print("\nTitle:", title)
        print("Labels:", matching_rows["label"].tolist())

print("\nANALYSIS COMPLETED!")
