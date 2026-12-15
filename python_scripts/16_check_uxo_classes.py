
from pathlib import Path
import json
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

UXO_ROOT = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
)

print("\nUXO CLASS DISTRIBUTION")
print("=" * 60)

for recording_dir in sorted(UXO_ROOT.iterdir()):

    if not recording_dir.is_dir():
        continue

    labels_dir = recording_dir / "labels"
    rgb_dir = recording_dir / "gopro"

    if not labels_dir.exists():
        continue

    rgb_frames = {
        p.stem for p in rgb_dir.glob("*.jpg")
    }

    class_counts = Counter()
    matching_counts = Counter()

    for json_path in labels_dir.glob("*.json"):

        try:
            with open(json_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            object_class = data.get("class", "unknown")

            class_counts[object_class] += 1

            if json_path.stem in rgb_frames:
                matching_counts[object_class] += 1

        except (json.JSONDecodeError, OSError):
            continue

    print(f"\nRecording: {recording_dir.name}")
    print("-" * 45)

    for object_class, count in sorted(matching_counts.items()):
        print(f"{object_class}: {count} matching annotations")

    print("Total matching annotations:", sum(matching_counts.values()))
