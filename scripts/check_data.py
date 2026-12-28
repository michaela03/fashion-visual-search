import pandas as pd

df = pd.read_csv("DATA/styles.csv", on_bad_lines="skip")

print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head(5))
print("\nMissing values:")
print(df.isna().sum())
