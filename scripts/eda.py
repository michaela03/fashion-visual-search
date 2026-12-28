import os

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

os.makedirs("reports/figures", exist_ok=True)

df = pd.read_csv("DATA/styles.csv", on_bad_lines="skip")
print("Total rows:", len(df))

missing = []
corrupted = []
valid_ids = []
sizes = []
modes = []

for img_id in df["id"]:
    path = f"DATA/images/{img_id}.jpg"

    if not os.path.exists(path):
        missing.append(img_id)
        continue

    try:
        with Image.open(path) as img:
            size = f"{img.width}x{img.height}"
            mode = img.mode
            img.verify()
        sizes.append(size)
        modes.append(mode)
        valid_ids.append(img_id)
    except Exception:
        corrupted.append(img_id)

print("\nValid images:", len(valid_ids))
print("Missing images:", len(missing), missing[:10])
print("Corrupted images:", len(corrupted), corrupted[:10])

print("\nImage sizes (width x height):")
print(pd.Series(sizes).value_counts())

print("\nColor modes:")
print(pd.Series(modes).value_counts())

valid_df = df[df["id"].isin(valid_ids)]

print("\nUnique masterCategory:", valid_df["masterCategory"].nunique())
print("Unique subCategory:", valid_df["subCategory"].nunique())
print("Unique articleType:", valid_df["articleType"].nunique())

article_counts = valid_df["articleType"].value_counts()
rare = article_counts[article_counts < 20]
print("\nRare articleType classes (< 20 images):", len(rare))
print("Images in rare classes:", rare.sum())
print(rare.tail(10))

valid_df["masterCategory"].value_counts().plot(kind="bar")
plt.title("Master Category Distribution")
plt.xlabel("Master Category")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("reports/figures/master_category_distribution.png")
plt.close()

article_counts.head(20).plot(kind="barh")
plt.title("Top 20 Article Types")
plt.xlabel("Count")
plt.ylabel("Article Type")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("reports/figures/top_article_types.png")
plt.close()

sample = valid_df.sample(12, random_state=42)
plt.figure(figsize=(10, 8))
i = 1
for _, row in sample.iterrows():
    img = Image.open(f"DATA/images/{row['id']}.jpg")
    plt.subplot(3, 4, i)
    plt.imshow(img)
    plt.title(f"{row['articleType']}\n({row['baseColour']})", fontsize=9)
    plt.axis("off")
    img.close()
    i += 1

plt.tight_layout()
plt.savefig("reports/figures/sample_images.png")
plt.close()

print("\nSaved 3 plots to reports/figures/")
