
from pathlib import Path
import json
from collections import Counter

PROJECT = Path(__file__).resolve().parent.parent
ORIGINAL = PROJECT / "original_datasets"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ------------------------------------------------
# 1. CHECK COU ANNOTATIONS
# ------------------------------------------------

print("\n" + "=" * 60)
print("1. COU ANNOTATION CHECK")
print("=" * 60)

cou_folder = ORIGINAL / "COU"

for json_file in cou_folder.rglob("*.json"):

    print("\nFile:", json_file.name)

    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        print("Top-level keys:", list(data.keys()))

        if "images" in data:
            print("Images in annotation:", len(data["images"]))

        if "annotations" in data:
            print("Object annotations:", len(data["annotations"]))

        if "categories" in data:
            print("Categories:", len(data["categories"]))
            for category in data["categories"][:10]:
                print(" ", category)

    except Exception as e:
        print("Could not read:", e)


# ------------------------------------------------
# 2. CHECK SUIM IMAGE AND MASK FOLDERS
# ------------------------------------------------

print("\n" + "=" * 60)
print("2. SUIM IMAGE AND MASK CHECK")
print("=" * 60)

suim_folder = ORIGINAL / "SUIM"

for folder in sorted(suim_folder.rglob("*")):

    if folder.is_dir():
        files = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if files:
            print(folder.relative_to(suim_folder))
            print(" Image files:", len(files))
            print(" Examples:", [p.name for p in files[:3]])


# ------------------------------------------------
# 3. CHECK UXO IMAGE TYPES
# ------------------------------------------------

print("\n" + "=" * 60)
print("3. UXO IMAGE TYPE CHECK")
print("=" * 60)

uxo_folder = ORIGINAL / "UXO"

image_counts = Counter()

for image in uxo_folder.rglob("*"):

    if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
        relative_parent = image.parent.relative_to(uxo_folder)
        image_counts[str(relative_parent)] += 1

print("\nImages grouped by folder:")

for folder, count in image_counts.most_common(30):
    print(folder, ":", count)


# ------------------------------------------------
# 4. CHECK UXO JSON LABEL STRUCTURE
# ------------------------------------------------

print("\n" + "=" * 60)
print("4. UXO LABEL CHECK")
print("=" * 60)

json_files = list(uxo_folder.rglob("*.json"))

print("Total JSON files:", len(json_files))

for json_file in json_files[:3]:

    print("\nExample:", json_file.relative_to(uxo_folder))

    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        print("Keys:", list(data.keys()))

        # Print a small preview only
        print("Preview:", str(data)[:700])

    except Exception as e:
        print("Could not read:", e)


print("\n" + "=" * 60)
print("ANNOTATION INSPECTION COMPLETED!")
print("=" * 60)
