
import pandas as pd

df = pd.read_csv("dataset/cleaned_news.csv")
df["title"] = df["title"].fillna("").str.lower()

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
    for topic, keywords in topics.items():
        if any(keyword in title for keyword in keywords):
            return topic
    return "Other"

df["topic"] = df["title"].apply(assign_topic)

print("\n========== TOPIC DISTRIBUTION ==========")
print(df["topic"].value_counts())

print("\n========== TOPIC DISTRIBUTION BY LABEL ==========")
print(pd.crosstab(df["topic"], df["label"]))

print("\nTOPIC ANALYSIS COMPLETED!")
