from flask import Flask, render_template, request
from predict_news import predict_news
from fact_check import search_fact_checks

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    fact_check_result = None
    headline = ""
    article = ""
    error = None

    if request.method == "POST":

        headline = request.form.get("headline", "").strip()
        article = request.form.get("article", "").strip()

        if not headline or not article:
            error = "Please enter both the headline and news article."

        else:
            try:
                prediction, confidence = predict_news(headline, article)
                fact_check_result = search_fact_checks(headline)

            except Exception as e:
                error = f"Something went wrong: {e}"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        fact_check_result=fact_check_result,
        headline=headline,
        article=article,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
