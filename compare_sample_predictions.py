
import re
import joblib
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

tfidf = joblib.load("dataset/tfidf_vectorizer.pkl")

models = {
    "Logistic Regression": joblib.load("dataset/logistic_model.pkl"),
    "Naive Bayes": joblib.load("dataset/naive_bayes_model.pkl"),
    "Passive Aggressive": joblib.load("dataset/passive_aggressive_model.pkl"),
    "Random Forest": joblib.load("dataset/random_forest_model.pkl")
}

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
    "Scientists have announced that drinking one glass of salt water every morning can cure all diseases within seven days. The government has secretly approved this treatment, but hospitals are hiding the information from the public.",

    "The Indian Space Research Organisation conducts scientific research and develops satellite launch vehicles and space technologies. Its missions include satellite communication, Earth observation and planetary exploration.",

    "A new report claims that every mobile phone will stop working worldwide next Monday unless users forward a special message to ten people. Experts have warned that people who ignore the message will permanently lose their phone access."
]

for i, news in enumerate(samples, start=1):

    cleaned_news = clean_text(news)
    news_vector = tfidf.transform([cleaned_news])

    print(f"\n========== SAMPLE {i} ==========")

    for model_name, model in models.items():

        prediction = model.predict(news_vector)[0]

        result = "FAKE NEWS" if prediction == 0 else "REAL NEWS"

        print(f"{model_name}: {result}")

print("\n========== COMPARISON COMPLETED ==========")
