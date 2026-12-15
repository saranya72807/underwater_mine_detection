
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RECORDING_NAME = "2023-09-21_105856"

RECORDING_DIR = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
    / RECORDING_NAME
)

RGB_DIR = RECORDING_DIR / "gopro"
LABEL_DIR = RECORDING_DIR / "labels"

print("Checking recording:", RECORDING_NAME)
print("------------------------------------")

# Find available RGB images
rgb_frames = {
    p.stem for p in RGB_DIR.glob("*.jpg")
}

# Find annotation JSON files
json_files = list(LABEL_DIR.glob("*.json"))

print("RGB images found:", len(rgb_frames))
print("JSON files found:", len(json_files))

print("\nSearching for incendiary grenade annotations...")

matches = []

for json_path in json_files:
    try:
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("class") == "incendiary_grenade":
            frame_number = json_path.stem

            if frame_number in rgb_frames:
                matches.append(frame_number)

    except (json.JSONDecodeError, OSError):
        continue

matches.sort()

print("\nMatching incendiary grenade frames:", len(matches))

for frame in matches[:20]:
    print("Frame:", frame)

if not matches:
    print("\nNo matching frames found in this recording.")
