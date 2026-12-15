
from pathlib import Path
import json
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

UXO_ROOT = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

total = 0
sonar_valid = 0
gopro_valid = 0
sonar_invalid = 0
gopro_invalid = 0
missing = 0

print("=" * 60)
print("UXO BOUNDING BOX VERIFICATION")
print("=" * 60)

for recording in sorted(UXO_ROOT.iterdir()):
    if not recording.is_dir():
        continue

    label_folder = recording / "labels"
    sonar_folder = recording / "aris_polar"
    gopro_folder = recording / "gopro"

    if not all(p.exists() for p in [
        label_folder, sonar_folder, gopro_folder
    ]):
        continue

    print(f"\nRecording: {recording.name}")

    record_total = 0
    record_sonar_valid = 0
    record_gopro_valid = 0
    record_sonar_invalid = 0
    record_gopro_invalid = 0
    record_missing = 0

    for json_path in sorted(label_folder.glob("*.json")):
        sonar_path = next(
            (p for p in sonar_folder.glob(json_path.stem + ".*")
             if p.suffix.lower() in IMAGE_EXTENSIONS),
            None
        )

        gopro_path = next(
            (p for p in gopro_folder.glob(json_path.stem + ".*")
             if p.suffix.lower() in IMAGE_EXTENSIONS),
            None
        )

        if sonar_path is None or gopro_path is None:
            record_missing += 1
            continue

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                box = json.load(f)

            x1 = float(box["x_min"])
            y1 = float(box["y_min"])
            x2 = float(box["x_max"])
            y2 = float(box["y_max"])

            if x1 >= x2 or y1 >= y2:
                raise ValueError("Invalid box coordinates")

            with Image.open(sonar_path) as img:
                sw, sh = img.size

            with Image.open(gopro_path) as img:
                gw, gh = img.size

            record_total += 1

            if x1 >= 0 and y1 >= 0 and x2 <= sw and y2 <= sh:
                record_sonar_valid += 1
            else:
                record_sonar_invalid += 1

            if x1 >= 0 and y1 >= 0 and x2 <= gw and y2 <= gh:
                record_gopro_valid += 1
            else:
                record_gopro_invalid += 1

        except Exception as error:
            print(f"Could not check {json_path.name}: {error}")

    total += record_total
    sonar_valid += record_sonar_valid
    gopro_valid += record_gopro_valid
    sonar_invalid += record_sonar_invalid
    gopro_invalid += record_gopro_invalid
    missing += record_missing

    print("Matched annotation records:", record_total)
    print("Sonar boxes inside image:", record_sonar_valid)
    print("GoPro boxes inside image:", record_gopro_valid)
    print("Sonar boxes outside image:", record_sonar_invalid)
    print("GoPro boxes outside image:", record_gopro_invalid)
    print("Missing image pairs:", record_missing)

print("\n" + "=" * 60)
print("OVERALL RESULTS")
print("=" * 60)

print("Matched annotation records:", total)
print("Sonar boxes inside image:", sonar_valid)
print("GoPro boxes inside image:", gopro_valid)
print("Sonar boxes outside image:", sonar_invalid)
print("GoPro boxes outside image:", gopro_invalid)
print("Missing image pairs:", missing)

print("\nVERIFICATION COMPLETED")
