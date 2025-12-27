import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split

CSV_PATH = "Data_Entry_2017.csv"
IMAGES_ROOT = "NIH"          # parent directory of images_001, images_002, ...
OUTPUT_DIR = "data"
SAMPLES_PER_CLASS = 5000     # adjust if needed

# ----------------------------
# Load metadata
# ----------------------------
df = pd.read_csv(CSV_PATH)

# ----------------------------
# Binary label mapping
# ----------------------------
df["label"] = df["Finding Labels"].apply(
    lambda x: "normal" if x == "No Finding" else "abnormal"
)

# ----------------------------
# Balance dataset
# ----------------------------
normal_df = df[df["label"] == "normal"].sample(
    n=SAMPLES_PER_CLASS, random_state=42
)
abnormal_df = df[df["label"] == "abnormal"].sample(
    n=SAMPLES_PER_CLASS, random_state=42
)

df = pd.concat([normal_df, abnormal_df]).sample(frac=1, random_state=42)

# ----------------------------
# Train / Val / Test split
# ----------------------------
train, temp = train_test_split(
    df, test_size=0.3, stratify=df["label"], random_state=42
)
val, test = train_test_split(
    temp, test_size=0.5, stratify=temp["label"], random_state=42
)

splits = {"train": train, "val": val, "test": test}

# ----------------------------
# Create directory structure
# ----------------------------
for split in splits:
    for label in ["normal", "abnormal"]:
        os.makedirs(f"{OUTPUT_DIR}/{split}/{label}", exist_ok=True)

# ----------------------------
# Helper: find image across folders
# ----------------------------
def find_image(image_name):
    for folder in os.listdir(IMAGES_ROOT):
        folder_path = os.path.join(IMAGES_ROOT, folder)
        if folder.startswith("images_") and os.path.isdir(folder_path):
            candidate = os.path.join(folder_path, image_name)
            if os.path.exists(candidate):
                return candidate
    return None

# ----------------------------
# Copy images
# ----------------------------
for split, data in splits.items():
    for _, row in data.iterrows():
        img_path = find_image(row["Image Index"])
        if img_path:
            dst = os.path.join(
                OUTPUT_DIR, split, row["label"], row["Image Index"]
            )
            shutil.copy(img_path, dst)

print("✅ NIH Chest X-ray dataset (original images) prepared successfully.")