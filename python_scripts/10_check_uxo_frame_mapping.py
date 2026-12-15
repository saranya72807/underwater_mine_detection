import json
from pathlib import Path
from PIL import Image

ROOT = Path("original_datasets/UXO/uxo_samples/2023-09-21_100927")

frame = "0300"

rgb_path = ROOT / "gopro" / f"{frame}.jpg"
sonar_path = ROOT / "aris_polar" / f"{frame}.png"
label_path = ROOT / "labels" / f"{frame}.json"

print("\n--- IMAGE DIMENSIONS ---")

for path in [rgb_path, sonar_path]:
    if path.exists():
        with Image.open(path) as img:
            print(path.name, ":", img.size, "Mode:", img.mode)
    else:
        print("MISSING:", path)

print("\n--- ANNOTATION ---")

if label_path.exists():
    with open(label_path, "r") as f:
        data = json.load(f)

    print(json.dumps(data, indent=4))
else:
    print("Missing label:", label_path)

print("\n--- METADATA FILES ---")

for filename in [
    "aris_frame_meta.csv",
    "gantry.csv",
    "notes.txt"
]:
    path = ROOT / filename
    print(filename, ":", "FOUND" if path.exists() else "MISSING")