import pandas as pd
import os

from src.preprocessing import preprocess
from src.model import train_model, train_random_forest
from src.evaluation import evaluate, feature_importance

# ---------- Load data ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Telco_customer_churn.xlsx")

df = pd.read_excel(DATA_PATH)

# ---------- Preprocess ----------
X, y = preprocess(df)

# ---------- Logistic Regression ----------
print("\n--- Logistic Regression ---")
model_lr, X_test, y_test = train_model(X, y)
evaluate(model_lr, X_test, y_test)

# ---------- Random Forest ----------
print("\n--- Random Forest ---")
model_rf, X_test, y_test = train_random_forest(X, y)
evaluate(model_rf, X_test, y_test)

# ---------- Feature Importance ----------
feature_importance(model_rf, X_test)
