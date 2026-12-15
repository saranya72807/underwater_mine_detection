
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "results" / "fastvit_test_evaluation.json"
)


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


print("Loading evaluation results...")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    evaluation = json.load(file)

results = evaluation["results"]

ious = []
class_matches = 0

thresholds = [0.10, 0.25, 0.50]

threshold_counts = Counter()

for item in results:

    iou = calculate_iou(
        item["predicted_box_normalized"],
        item["ground_truth_box_normalized"]
    )

    ious.append(iou)

    if item["predicted_class"] == item["ground_truth_class"]:
        class_matches += 1

    for threshold in thresholds:

        if iou >= threshold:
            threshold_counts[threshold] += 1


total = len(ious)

average_iou = sum(ious) / total if total else 0

print("\n" + "=" * 45)
print("BOUNDING BOX ANALYSIS")
print("=" * 45)

print("Total images:", total)

print("Average IoU:", round(average_iou, 4))
print("Minimum IoU:", round(min(ious), 4))
print("Maximum IoU:", round(max(ious), 4))

for threshold in thresholds:

    count = threshold_counts[threshold]

    print(
        f"IoU >= {threshold:.2f}: "
        f"{count}/{total} "
        f"({count / total * 100:.2f}%)"
    )

print(
    "\nCorrect class predictions:",
    f"{class_matches}/{total}",
    f"({class_matches / total * 100:.2f}%)"
)

print("=" * 45)
print("ANALYSIS COMPLETED!")
