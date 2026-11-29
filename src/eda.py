import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Telco_customer_churn.xlsx")

df = pd.read_excel(DATA_PATH)

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns)

print("\nChurn Distribution:")
print(df['Churn Value'].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())
