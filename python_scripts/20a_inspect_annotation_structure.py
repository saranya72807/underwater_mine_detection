
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "processed_datasets"
    / "annotations"
    / "uxo_rgb_annotations.json"
)

with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

print("Top-level data type:", type(data))
print("Top-level length:", len(data))

if isinstance(data, dict):
    print("\nTop-level keys:")
    for key, value in data.items():
        print(f"\nKey: {key}")
        print("Value type:", type(value))
        if isinstance(value, list):
            print("List length:", len(value))
            if value:
                print("First item:", value[0])
        elif isinstance(value, dict):
            print("Nested keys:", list(value.keys())[:20])
        else:
            print("Value:", value)

elif isinstance(data, list):
    print("\nFirst item:", data[0] if data else "Empty list")
