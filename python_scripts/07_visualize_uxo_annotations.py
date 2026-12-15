
from pathlib import Path
import json
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RECORDING = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
    / "2023-09-20_180722"
)

OUTPUT = PROJECT_ROOT / "results" / "uxo_visual_check"
OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLES = ["0001", "0100", "0300", "0500", "0700"]

for stem in SAMPLES:
    label_path = RECORDING / "labels" / f"{stem}.json"
    sonar_path = RECORDING / "aris_polar" / f"{stem}.png"
    gopro_path = RECORDING / "gopro" / f"{stem}.jpg"

    if not all(p.exists() for p in [
        label_path, sonar_path, gopro_path
    ]):
        print(f"Skipping {stem}: a file is missing.")
        continue

    with open(label_path, "r", encoding="utf-8") as f:
        annotation = json.load(f)

    x1 = annotation["x_min"]
    y1 = annotation["y_min"]
    x2 = annotation["x_max"]
    y2 = annotation["y_max"]

    for image_path, modality in [
        (gopro_path, "RGB"),
        (sonar_path, "SONAR")
    ]:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            draw = ImageDraw.Draw(img)

            draw.rectangle(
                [x1, y1, x2, y2],
                outline="red",
                width=5
            )

            draw.text(
                (10, 10),
                f"{modality} | {annotation['class']}",
                fill="yellow",
                stroke_width=2,
                stroke_fill="black"
            )

            output_path = OUTPUT / f"{stem}_{modality}.jpg"
            img.save(output_path, quality=95)

            print("Saved:", output_path)

print("\nVISUALIZATION COMPLETED")
