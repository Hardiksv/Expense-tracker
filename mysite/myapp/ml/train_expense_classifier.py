# mysite/myapp/ml/train_expense_classifier.py

import os
import django
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from datetime import datetime
from scipy.sparse import hstack

# ------------- DJANGO SETUP (for standalone script) -------------
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
# BASE_DIR = ...\expansetracker\mysite  (jaha manage.py hai)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "mysite.settings")
django.setup()

from myapp.models import Expense  # noqa: E402


# ------------- LOAD DATA FROM DATABASE -------------
def load_data():
    # 1) DB se data
    qs = Expense.objects.all().values("description", "amount", "date", "category")
    df_db = pd.DataFrame.from_records(qs)

    # 2) CSV se extra training data
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_expense_training_data.csv")
    df_csv = pd.DataFrame()

    if os.path.exists(csv_path):
        df_csv = pd.read_csv(csv_path)
        print(f"Loaded extra training data from CSV: {len(df_csv)} rows")
    else:
        print("No extra CSV training data found.")

    # 3) DB + CSV ko combine karo
    frames = []
    if not df_db.empty:
        frames.append(df_db)
    if not df_csv.empty:
        frames.append(df_csv)

    if not frames:
        raise ValueError("No training data available (neither DB nor CSV).")

    df = pd.concat(frames, ignore_index=True)

    # Clean / feature engineering
    df["description"] = df["description"].fillna("").astype(str).str.lower()
    df["amount"] = df["amount"].astype(float)
    df["date"] = pd.to_datetime(df["date"])

    allowed_categories = ["FOOD", "RENT", "TRAVEL", "SHOPPING", "BILLS", "PERSONAL", "OTHER"]
    df["category"] = df["category"].astype(str).str.upper().str.strip()
    df = df[df["category"].isin(allowed_categories)]

    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    return df



def train_and_save_model():
    df = load_data()

    print("Total samples:", len(df))
    print("Class distribution:")
    print(df["category"].value_counts())

    X_text = df["description"]
    X_num = df[["amount", "month", "day_of_week", "is_weekend"]]
    y = df["category"]

    # Text vectorization
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_text_tfidf = tfidf.fit_transform(X_text)

    # Combine text + numeric features
    X_full = hstack([X_text_tfidf, X_num.values])

    # --------- SIMPLE TRAINING (NO TRAIN/TEST SPLIT) ---------
    # Chhota / imbalanced data handle karne ke liye hum poore data pe train kar rahe hain
    clf = LogisticRegression(max_iter=300)
    clf.fit(X_full, y)

    # --------- SAVE MODEL + VECTORIZER ---------
    models_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "ml_models"
    )
    models_dir = os.path.normpath(models_dir)

    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    model_path = os.path.join(models_dir, "expense_classifier.pkl")
    vectorizer_path = os.path.join(models_dir, "expense_tfidf.pkl")

    joblib.dump(clf, model_path)
    joblib.dump(tfidf, vectorizer_path)

    print(f"Saved classifier to: {model_path}")
    print(f"Saved vectorizer to: {vectorizer_path}")


if __name__ == "__main__":
    train_and_save_model()
