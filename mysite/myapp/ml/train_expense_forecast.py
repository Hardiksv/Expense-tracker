# myapp/ml/train_expense_forecast.py

import os
import django
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

# ------------------- DJANGO SETUP -------------------
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "mysite.settings")
django.setup()

from myapp.models import Expense  # noqa: E402


def load_monthly_data():
    qs = Expense.objects.all().values("amount", "date")
    df = pd.DataFrame.from_records(qs)

    if df.empty:
        raise ValueError("No expenses in database yet to train forecast model.")

    # Convert to proper types
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = df["amount"].astype(float)

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Sirf amount ka sum karo, date ka nahi
    monthly_df = (
        df.groupby(["year", "month"], as_index=False)
          .agg({"amount": "sum"})
    )

    # Time index feature
    monthly_df["month_number"] = (
        (monthly_df["year"] - monthly_df["year"].min()) * 12 + monthly_df["month"]
    )

    return monthly_df



def train_forecast_model():
    df = load_monthly_data()

    print("Training Data:")
    print(df)

    X = df[["month_number"]]  # input feature
    y = df["amount"]          # target

    model = LinearRegression()
    model.fit(X, y)

    # Next month prediction offset
    next_month_number = df["month_number"].max() + 1
    next_prediction = model.predict([[next_month_number]])

    print(f"Next Month Forecast: ₹{next_prediction[0]:.2f}")

    # Save model
    models_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "ml_models"
    )
    models_dir = os.path.normpath(models_dir)

    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    model_path = os.path.join(models_dir, "forecast_model.pkl")
    joblib.dump(model, model_path)

    print(f"Saved forecast model to: {model_path}")


if __name__ == "__main__":
    train_forecast_model()
