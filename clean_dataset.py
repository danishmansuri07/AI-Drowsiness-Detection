
import pandas as pd

# Load original dataset
df = pd.read_csv("dataset.csv")

print("Original samples:", len(df))
print("\nOriginal label counts:")
print(df["label"].value_counts())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check invalid labels and feature values
features = [
    "EAR",
    "MAR",
    "eye_closed_duration",
    "mouth_open_duration"
]

print("\nInvalid labels:")
print(df[~df["label"].isin(["alert", "drowsy"])])

print("\nFeature values outside expected ranges:")
for col in features:
    print(
        col,
        "values below 0:",
        (df[col] < 0).sum()
    )

# Save a separate copy without changing original data
df.to_csv("dataset_checked.csv", index=False)

print("\nQuality check complete.")
print("Original dataset is unchanged.")
print("Copy saved as dataset_checked.csv")
