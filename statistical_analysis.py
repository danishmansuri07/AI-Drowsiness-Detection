
import pandas as pd

# Read collected dataset
df = pd.read_csv("dataset.csv")

print("\n===== DATASET SUMMARY =====")
print("Total samples:", len(df))
print("\nSamples per label:")
print(df["label"].value_counts())

# Statistical values of numerical features
features = [
    "EAR",
    "MAR",
    "eye_closed_duration",
    "mouth_open_duration"
]

print("\n===== OVERALL STATISTICS =====")
print(df[features].describe().round(3))

print("\n===== STATISTICS BY LABEL =====")
print(df.groupby("label")[features].mean().round(3))
