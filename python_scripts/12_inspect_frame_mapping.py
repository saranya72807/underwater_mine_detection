import csv
from pathlib import Path

ROOT = Path(
    "original_datasets/UXO/uxo_samples/2023-09-21_100927"
)

csv_path = ROOT / "aris_frame_meta.csv"

columns_to_check = [
    "FrameIndex",
    "SourceFrame",
    "sonarTimeStamp",
    "FrameTime",
    "TargetPresent",
    "TargetRange",
    "TargetBearing",
    "SonarX",
    "SonarY",
    "SonarZ",
    "SonarTilt",
    "SonarRoll"
]

print("\n--- ARIS FRAME MAPPING ---")

with open(csv_path, "r", newline="") as f:
    reader = csv.DictReader(f)

    print("Available columns:", reader.fieldnames)

    rows = list(reader)

    for row in rows:
        try:
            frame_index = int(float(row["FrameIndex"]))
        except (ValueError, TypeError):
            continue

        if 295 <= frame_index <= 305:
            print("\nFrameIndex:", frame_index)

            for column in columns_to_check:
                if column in row:
                    print(f"{column}: {row[column]}")

print("\n--- GANTRY FRAME MAPPING ---")

gantry_path = ROOT / "gantry.csv"

with open(gantry_path, "r", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        try:
            frame_index = int(float(row["aris_frame_idx"]))
        except (ValueError, TypeError):
            continue

        if 295 <= frame_index <= 305:
            print(row)

print("\nInspection completed.")