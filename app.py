
import os
import sqlite3

from dotenv import load_dotenv

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from predict_news import predict_news
from fact_check import search_fact_checks


# Load environment variables from .env
load_dotenv()

app = Flask(__name__)

# Secret key for secure sessions
app.secret_key = os.getenv("FLASK_SECRET_KEY")

if not app.secret_key:
    raise RuntimeError(
        "FLASK_SECRET_KEY is missing from your .env file."
    )

# Session configuration
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# SQLite database location
DATABASE = os.path.join(app.root_path, "auth.db")


# ---------------- DATABASE CONNECTION ----------------

def get_db_connection():

    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row

    return conn


# ---------------- REGISTER ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if session.get("user_id"):
        return redirect(url_for("home"))

    error = None
    full_name = ""
    email = ""

    if request.method == "POST":

        full_name = request.form.get(
            "full_name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")
        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not full_name or not email or not password or not confirm_password:

            error = "Please fill in all fields."

        elif "@" not in email or "." not in email.split("@")[-1]:

            error = "Please enter a valid email address."

        elif len(password) < 8:

            error = "Password must contain at least 8 characters."

        elif password != confirm_password:

            error = "Passwords do not match."

        else:

            # Hash the password before saving it
            password_hash = generate_password_hash(password)

            conn = get_db_connection()

            try:

                conn.execute(
                    """
                    INSERT INTO users
                    (full_name, email, password_hash)
                    VALUES (?, ?, ?)
                    """,
                    (full_name, email, password_hash)
                )

                conn.commit()
                conn.close()

                return render_template(
                    "login.html",
                    success="Account created successfully! Please log in."
                )

            except sqlite3.IntegrityError:

                conn.close()
                error = "An account with this email already exists."

            except Exception:

                conn.close()
                error = "Unable to create account. Please try again."

    return render_template(
        "register.html",
        error=error,
        full_name=full_name,
        email=email
    )


# ---------------- LOGIN ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if session.get("user_id"):
        return redirect(url_for("home"))

    error = None
    email = ""

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        conn = get_db_connection()

        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(
            user["password_hash"], password
        ):

            # Start a fresh session
            session.clear()

            session["user_id"] = user["id"]
            session["full_name"] = user["full_name"]

            return redirect(url_for("home"))

        error = "Invalid email address or password."

    return render_template(
        "login.html",
        error=error,
        email=email
    )


# ---------------- LOGOUT ----------------

@app.route("/logout", methods=["GET", "POST"])
def logout():

    session.clear()

    return redirect(url_for("login"))


# ---------------- NEWS ANALYZER ----------------

@app.route("/", methods=["GET", "POST"])
def home():

    # Protect the analyzer from unauthenticated users
    if not session.get("user_id"):
        return redirect(url_for("login"))

    prediction = None
    confidence = None
    fact_check_result = None

    headline = ""
    article = ""
    error = None

    if request.method == "POST":

        headline = request.form.get(
            "headline", ""
        ).strip()

        article = request.form.get(
            "article", ""
        ).strip()

        if not headline or not article:

            error = "Please enter both the headline and news article."

        else:

            try:

                prediction, confidence = predict_news(
                    headline, article
                )

                fact_check_result = search_fact_checks(
                    headline
                )

            except Exception as e:

                error = f"Something went wrong: {e}"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        fact_check_result=fact_check_result,
        headline=headline,
        article=article,
        error=error,
        full_name=session.get("full_name")
    )


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":

    app.run(debug=True)
