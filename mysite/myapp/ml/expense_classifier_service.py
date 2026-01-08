import os
import joblib
import numpy as np
from datetime import date

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "ml_models")

_classifier = None
_vectorizer = None


def _load_models():
    global _classifier, _vectorizer
    if _classifier is None or _vectorizer is None:
        model_path = os.path.join(MODELS_DIR, "expense_classifier.pkl")
        vectorizer_path = os.path.join(MODELS_DIR, "expense_tfidf.pkl")

        if not (os.path.exists(model_path) and os.path.exists(vectorizer_path)):
            raise FileNotFoundError(
                "Trained classifier not found. Run train_expense_classifier first."
            )

        _classifier = joblib.load(model_path)
        _vectorizer = joblib.load(vectorizer_path)


def predict_category(description: str, amount: float, expense_date: date):
    """
    Return predicted category label as string.
    """
    _load_models()

    
    if expense_date is None:
        expense_date = date.today()

    month = expense_date.month
    day_of_week = expense_date.weekday()
    is_weekend = 1 if day_of_week in (5, 6) else 0

    text_vec = _vectorizer.transform([description or ""])

    numeric_features = np.array([[amount, month, day_of_week, is_weekend]])

    from scipy.sparse import hstack

    X = hstack([text_vec, numeric_features])

    pred = _classifier.predict(X)[0]
    return pred
