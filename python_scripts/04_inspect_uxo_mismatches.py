
from pathlib import Path
import json
from difflib import get_close_matches

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Recording with the mismatch
RECORDING = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
    / "2023-09-21_100927"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

print("=" * 65)
print("UXO ANNOTATION MISMATCH INSPECTION")
print("=" * 65)

if not RECORDING.exists():
    print("ERROR: Recording folder not found:")
    print(RECORDING)
    raise SystemExit(1)

# Find sonar and GoPro folders
sonar_folder = RECORDING / "aris_polar"
gopro_folder = RECORDING / "gopro"

if not sonar_folder.exists() or not gopro_folder.exists():
    print("ERROR: aris_polar or gopro folder not found.")
    raise SystemExit(1)

# Collect image filenames
sonar_images = {
    p.stem: p for p in sonar_folder.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
}

gopro_images = {
    p.stem: p for p in gopro_folder.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
}

# Find JSON annotation files in the recording
json_files = [
    p for p in RECORDING.rglob("*.json")
    if p.is_file()
]

print(f"\nSonar images: {len(sonar_images)}")
print(f"GoPro images: {len(gopro_images)}")
print(f"JSON files: {len(json_files)}")

# Check each JSON filename against both image folders
unmatched = []

for json_path in json_files:
    stem = json_path.stem

    if stem not in sonar_images and stem not in gopro_images:
        unmatched.append(json_path)

print("\n" + "=" * 65)
print(f"UNMATCHED JSON FILES: {len(unmatched)}")
print("=" * 65)

# Show unmatched filenames and possible similar image names
all_image_stems = list(set(sonar_images) | set(gopro_images))

for index, json_path in enumerate(unmatched, start=1):
    print(f"\n{index}. JSON: {json_path.relative_to(RECORDING)}")

    similar = get_close_matches(
        json_path.stem,
        all_image_stems,
        n=3,
        cutoff=0.5
    )

    if similar:
        print("   Similar image filenames:", similar)
    else:
        print("   No similar image filename found.")

    # Display annotation content for inspection
    try:
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        print("   Annotation content:", data)

    except Exception as error:
        print("   Could not read JSON:", error)

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("No original files were changed.")
print("=" * 65)
