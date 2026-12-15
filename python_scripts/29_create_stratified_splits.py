
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_DIR = ROOT / "processed_datasets" / "annotations"
SOURCE = ANNOTATION_DIR / "uxo_rgb_annotations.json"

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

random.seed(SEED)

print("Loading original annotations...")

with open(SOURCE, encoding="utf-8") as f:
    dataset = json.load(f)

annotations = dataset["annotations"]

# Group all annotations belonging to the same image.
image_groups = defaultdict(list)

for item in annotations:
    image_groups[item["image_path"]].append(item)

# Separate image groups by class.
class_groups = defaultdict(list)

for image_path, records in image_groups.items():

    class_ids = {item["class_id"] for item in records}

    if len(class_ids) != 1:
        raise ValueError(
            f"Image contains multiple classes: {image_path}"
        )

    class_id = next(iter(class_ids))
    class_groups[class_id].append(records)

train_data = []
val_data = []
test_data = []

print("\nCreating stratified image-level splits...")

for class_id, groups in sorted(class_groups.items()):

    random.shuffle(groups)

    total = len(groups)

    val_count = round(total * VAL_RATIO)
    test_count = round(total * (1 - TRAIN_RATIO - VAL_RATIO))

    train_count = total - val_count - test_count

    train_groups = groups[:train_count]
    val_groups = groups[train_count:train_count + val_count]
    test_groups = groups[train_count + val_count:]

    for group in train_groups:
        train_data.extend(group)

    for group in val_groups:
        val_data.extend(group)

    for group in test_groups:
        test_data.extend(group)

    print(
        f"Class {class_id}: "
        f"Train={len(train_groups)}, "
        f"Validation={len(val_groups)}, "
        f"Test={len(test_groups)}"
    )

# Shuffle records within each split.
random.shuffle(train_data)
random.shuffle(val_data)
random.shuffle(test_data)

splits = {
    "train": train_data,
    "val": val_data,
    "test": test_data
}

# Verify all classes appear in all splits.
expected_classes = set(class_groups.keys())

for name, records in splits.items():

    found_classes = {item["class_id"] for item in records}

    if found_classes != expected_classes:
        raise ValueError(
            f"{name} is missing classes: "
            f"{expected_classes - found_classes}"
        )

# Check image separation.
image_sets = {
    name: {item["image_path"] for item in records}
    for name, records in splits.items()
}

assert image_sets["train"].isdisjoint(image_sets["val"])
assert image_sets["train"].isdisjoint(image_sets["test"])
assert image_sets["val"].isdisjoint(image_sets["test"])

# Back up existing split files before replacing them.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for name, records in splits.items():

    output = ANNOTATION_DIR / f"uxo_{name}.json"

    if output.exists():
        backup = ANNOTATION_DIR / (
            f"uxo_{name}.backup_{timestamp}.json"
        )
        shutil.copy2(output, backup)
        print("Backup created:", backup.name)

    with open(output, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=4)

    counts = Counter(str(item["class_id"]) for item in records)

    print(f"\n{name.upper()} DATASET")
    print("Total annotations:", len(records))
    print("Class distribution:", dict(counts))
    print("Saved:", output)

print("\nIMAGE SEPARATION: PASSED")
print("ALL THREE CLASSES: PRESENT IN ALL SPLITS")
print("\nTEMPORARY STRATIFIED SPLITTING COMPLETED!")
