# myapp/ml/expense_forecast_service.py

import os
from datetime import date
import pandas as pd
import joblib
from django.db.models import Sum
from myapp.models import Expense

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "ml_models")

_forecast_model = None


def _load_model():
    global _forecast_model
    if _forecast_model is None:
        model_path = os.path.join(MODELS_DIR, "forecast_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                "Forecast model not found. Run train_expense_forecast first."
            )
        _forecast_model = joblib.load(model_path)


def predict_next_month_total():
    """
    Returns dict:
    {
        "next_year": int,
        "next_month": int,
        "predicted_total": float
    }
    """
    _load_model()

    # DB se month-wise aggregate
    qs = (
        Expense.objects
        .values("date__year", "date__month")
        .annotate(total_amount=Sum("amount"))
        .order_by("date__year", "date__month")
    )

    df = pd.DataFrame.from_records(qs)

    if df.empty:
        return None

    df.rename(
        columns={"date__year": "year", "date__month": "month", "total_amount": "amount"},
        inplace=True,
    )

    df["amount"] = df["amount"].astype(float)

    # Same month_number logic as training
    df["month_number"] = (
        (df["year"] - df["year"].min()) * 12 + df["month"]
    )

    last_row = df.iloc[-1]
    last_year = int(last_row["year"])
    last_month = int(last_row["month"])

    # Next month year/month
    if last_month == 12:
        next_month = 1
        next_year = last_year + 1
    else:
        next_month = last_month + 1
        next_year = last_year

    next_month_number = df["month_number"].max() + 1

    # Model prediction
    predicted = _forecast_model.predict([[next_month_number]])[0]

    return {
        "next_year": next_year,
        "next_month": next_month,
        "predicted_total": round(float(predicted), 2),
    }
