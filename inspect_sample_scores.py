
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

tfidf = joblib.load("dataset/tfidf_vectorizer.pkl")
model = joblib.load("dataset/logistic_model.pkl")

stop_words = set(stopwords.words("english"))
stop_words.difference_update({"no", "nor", "not"})

lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

samples = [
    "Drinking salt water every morning can cure all diseases within seven days. Hospitals are hiding this treatment.",

    "The Indian Space Research Organisation develops satellite launch vehicles and space technologies.",

    "Every mobile phone will stop working worldwide next Monday unless users forward a special message to ten people."
]

for i, news in enumerate(samples, start=1):

    vector = tfidf.transform([clean_text(news)])

    probabilities = model.predict_proba(vector)[0]

    print("\nSAMPLE", i)
    print("Fake News score:", round(probabilities[0] * 100, 2), "%")
    print("Real News score:", round(probabilities[1] * 100, 2), "%")

print("\nSCORE INSPECTION COMPLETED!")
