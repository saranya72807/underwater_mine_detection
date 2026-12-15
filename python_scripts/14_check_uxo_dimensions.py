
import json
from pathlib import Path
from PIL import Image

recordings = [
    "2023-09-20_180722",
    "2023-09-21_100927",
]

frame = "0300"

for recording in recordings:
    root = Path("original_datasets/UXO/uxo_samples") / recording

    print("\nRecording:", recording)

    for name, image_path in [
        ("RGB", root / "gopro" / f"{frame}.jpg"),
        ("SONAR", root / "aris_polar" / f"{frame}.png"),
    ]:
        with Image.open(image_path) as image:
            print(f"{name} dimensions: {image.width} x {image.height}")

    label_path = root / "labels" / f"{frame}.json"

    with open(label_path, "r") as f:
        label = json.load(f)

    print("Class:", label["class"])
    print(
        "Annotation width:",
        label["x_max"] - label["x_min"]
    )
    print(
        "Annotation height:",
        label["y_max"] - label["y_min"]
    )
    print(
        "Bounding box:",
        label["x_min"],
        label["y_min"],
        label["x_max"],
        label["y_max"]
    )
