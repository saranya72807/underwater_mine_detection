
import json
import random
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "processed_datasets"
    / "annotations"
    / "uxo_rgb_annotations.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "processed_datasets"
    / "annotations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# RECORDING-LEVEL SPLIT
# --------------------------------------------------

TRAIN_RECORDINGS = [
    "2023-09-20_180722",
    "2023-09-21_100927",
    "2023-09-21_123500",
]

VAL_RECORDINGS = [
    "2023-09-21_105856",
]

TEST_RECORDINGS = [
    "2023-09-21_124735",
]

# --------------------------------------------------
# LOAD ANNOTATIONS
# --------------------------------------------------

print("Loading UXO annotations...")


with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

annotations = dataset["annotations"]
print("Total annotations:", len(annotations))

# --------------------------------------------------
# SPLIT DATA
# --------------------------------------------------

train_data = []
val_data = []
test_data = []

for item in annotations:

    recording = item["recording"]

    if recording in TRAIN_RECORDINGS:
        train_data.append(item)

    elif recording in VAL_RECORDINGS:
        val_data.append(item)

    elif recording in TEST_RECORDINGS:
        test_data.append(item)

    else:
        print("WARNING: Unknown recording:", recording)

# --------------------------------------------------
# SAVE SPLITS
# --------------------------------------------------

splits = {
    "train": train_data,
    "val": val_data,
    "test": test_data,
}

for split_name, split_data in splits.items():

    output_file = OUTPUT_DIR / f"uxo_{split_name}.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(split_data, file, indent=4)

    print(f"\n{split_name.upper()} annotations:", len(split_data))
    print("Saved:", output_file)

    class_counts = Counter(
        item["class_name"] for item in split_data
    )

    print("Class distribution:")

    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count}")

# --------------------------------------------------
# CHECK RECORDING SEPARATION
# --------------------------------------------------

train_groups = {item["recording"] for item in train_data}
val_groups = {item["recording"] for item in val_data}
test_groups = {item["recording"] for item in test_data}

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

print("\nRecording separation check: PASSED")

print("\nTraining recordings:", sorted(train_groups))
print("Validation recordings:", sorted(val_groups))
print("Testing recordings:", sorted(test_groups))

print("\nDATASET SPLITTING COMPLETED!")
