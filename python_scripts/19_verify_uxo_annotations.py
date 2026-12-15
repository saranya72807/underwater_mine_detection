
from pathlib import Path
import json
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "processed_datasets"
    / "annotations"
    / "uxo_rgb_annotations.json"
)

print("=" * 55)
print("VERIFYING FASTVIT UXO ANNOTATIONS")
print("=" * 55)

with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

records = data["annotations"]

class_counts = Counter()
recording_counts = Counter()

errors = []

for index, record in enumerate(records):

    image_path = PROJECT_ROOT / record["image_path"]

    if not image_path.exists():
        errors.append(f"Missing image: {record['image_path']}")

    class_id = record["class_id"]
    class_name = record["class_name"]

    if data["class_mapping"].get(class_name) != class_id:
        errors.append(f"Invalid class mapping: record {index}")

    box = record["bbox_normalized_xyxy"]

    if len(box) != 4:
        errors.append(f"Invalid box length: record {index}")
        continue

    x1, y1, x2, y2 = box

    if not (
        0 <= x1 < x2 <= 1
        and 0 <= y1 < y2 <= 1
    ):
        errors.append(f"Invalid normalized box: record {index}")

    class_counts[class_name] += 1
    recording_counts[record["recording"]] += 1

print("\nTOTAL RECORDS:", len(records))

print("\nCLASS COUNTS")
for name, count in sorted(class_counts.items()):
    print(f"{name}: {count}")

print("\nRECORDING COUNTS")
for name, count in sorted(recording_counts.items()):
    print(f"{name}: {count}")

print("\nVALIDATION ERRORS:", len(errors))

for error in errors[:20]:
    print(error)

if not errors:
    print("\nSUCCESS: All annotations passed verification!")
else:
    print("\nWARNING: Please inspect the errors.")

