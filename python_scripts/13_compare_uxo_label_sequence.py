import json
from pathlib import Path

from PIL import Image

ROOT = Path(
    "original_datasets/UXO/uxo_samples/2023-09-21_100927"
)

frames = ["0100", "0200", "0300", "0400", "0500", "0600", "0700"]

print("\n--- UXO LABEL SEQUENCE CHECK ---")

for frame in frames:

    rgb = ROOT / "gopro" / f"{frame}.jpg"
    sonar = ROOT / "aris_polar" / f"{frame}.png"
    label = ROOT / "labels" / f"{frame}.json"

    print(f"\nFRAME {frame}")

    if not rgb.exists():
        print("RGB image missing")
        continue

    if not label.exists():
        print("JSON annotation missing")
        continue

    with Image.open(rgb) as img:
        print("RGB dimensions:", img.size)

    if sonar.exists():
        with Image.open(sonar) as img:
            print("Sonar dimensions:", img.size)

    with open(label, "r") as f:
        data = json.load(f)

    print("Class:", data.get("class"))
    print(
        "Bounding box:",
        data.get("x_min"),
        data.get("y_min"),
        data.get("x_max"),
        data.get("y_max")
    )

print("\nSequence check completed.")