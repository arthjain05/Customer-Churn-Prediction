import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

DROP_COLS = [
    "CustomerID",
    "Churn Label",
    "Churn Reason",
    "Churn Score",
    "Lat Long",
    "Zip Code",
    "City",
    "State",
    "Country"
]

def preprocess(df):
    df = df.drop(columns=DROP_COLS)

    # Convert numeric safely
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df = df.dropna()

    # Encode categorical columns
    categorical_cols = df.select_dtypes(include="object").columns
    for col in categorical_cols:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    X = df.drop("Churn Value", axis=1)
    y = df["Churn Value"]

    # 🔥 Scale BUT keep column names
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns,
        index=X.index
    )

    return X_scaled, y
