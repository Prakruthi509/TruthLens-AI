
import re
import joblib
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from fact_check import search_fact_checks

# Download required NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# Load trained ML model and TF-IDF vectorizer
tfidf = joblib.load("dataset/tfidf_vectorizer.pkl")
model = joblib.load("dataset/calibrated_sgd_model.pkl")

stop_words = set(stopwords.words("english"))
stop_words.difference_update({"no", "nor", "not"})

lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


def predict_news(title, article):

    combined_text = title + " " + article
    cleaned_news = clean_text(combined_text)

    news_vector = tfidf.transform([cleaned_news])

    prediction = model.predict(news_vector)[0]
    probabilities = model.predict_proba(news_vector)[0]

    class_index = list(model.classes_).index(prediction)
    confidence = probabilities[class_index] * 100

    result = "FAKE NEWS" if prediction == 0 else "REAL NEWS"

    return result, confidence


def display_fact_check(title):

    print("\n========== INTERNET FACT CHECK ==========")

    result = search_fact_checks(title)

    print("Status:", result["status"])
    print("Message:", result["message"])

    if result["reviews"]:

        for i, review in enumerate(result["reviews"], 1):

            print(f"\n--- Fact Check {i} ---")
            print("Claim:", review["claim"])
            print("Publisher:", review["publisher"])
            print("Rating:", review["rating"])
            print("Review title:", review["title"])
            print("Review date:", review["date"])
            print("Source:", review["url"])

    else:
        print("\nNo matching published fact-check reviews found.")
        print("Final verification status: UNVERIFIED")


if __name__ == "__main__":

    print("\n========== FAKE NEWS DETECTION SYSTEM ==========")

    headline = input("\nEnter news headline: ")
    article = input("\nEnter news article: ")

    # ML prediction
    prediction, confidence = predict_news(headline, article)

    print("\n========== MACHINE LEARNING RESULT ==========")
    print("Prediction:", prediction)
    print(f"Model confidence: {confidence:.2f}%")

    # Internet-based fact-check
    display_fact_check(headline)

    print("\n========== FINAL REPORT ==========")
    print("ML Prediction:", prediction)
    print(f"ML Confidence: {confidence:.2f}%")
    print("External fact-check: See publisher reviews above.")
    print("\nNote: ML confidence is not proof of factual accuracy.")
    print("No matching fact-check means UNVERIFIED, not REAL.")
