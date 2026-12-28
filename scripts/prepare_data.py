import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

os.makedirs("DATA/processed", exist_ok=True)

df = pd.read_csv("DATA/styles.csv", on_bad_lines="skip")
print("Initial rows:", len(df))

df["image_path"] = df["id"].apply(lambda img_id: f"DATA/images/{img_id}.jpg")
df = df[df["image_path"].apply(os.path.exists)]
print("After removing missing images:", len(df))

fashion_categories = ["Apparel", "Accessories", "Footwear"]
df = df[df["masterCategory"].isin(fashion_categories)]
print("After keeping fashion categories:", len(df))

counts = df["articleType"].value_counts()
valid_classes = counts[counts >= 20].index
df = df[df["articleType"].isin(valid_classes)].copy()
print("After removing rare classes (< 20):", len(df))

for col in ["baseColour", "season", "usage", "productDisplayName"]:
    df[col] = df[col].fillna("Unknown")

classes = sorted(df["articleType"].unique())
label_to_idx = {name: idx for idx, name in enumerate(classes)}
df["label"] = df["articleType"].map(label_to_idx)

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42,
)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42,
)

train_df.to_csv("DATA/processed/train.csv", index=False)
val_df.to_csv("DATA/processed/val.csv", index=False)
test_df.to_csv("DATA/processed/test.csv", index=False)

with open("DATA/processed/label_map.json", "w") as f:
    json.dump(label_to_idx, f, indent=2)

print("\nClasses:", len(classes))
print("Train rows:", len(train_df), "| classes:", train_df["label"].nunique())
print("Val rows:", len(val_df), "| classes:", val_df["label"].nunique())
print("Test rows:", len(test_df), "| classes:", test_df["label"].nunique())
print("\nSaved splits and label_map.json to DATA/processed/")
