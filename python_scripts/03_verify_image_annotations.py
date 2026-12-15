
from pathlib import Path
from collections import Counter
from PIL import Image
import json

PROJECT = Path(__file__).resolve().parent.parent
ORIGINAL = PROJECT / "original_datasets"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_images(folder):
    return [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ] if folder.exists() else []


# ==================================================
# 1. COU IMAGE AND ANNOTATION VERIFICATION
# ==================================================

print("\n" + "=" * 60)
print("1. COU VERIFICATION")
print("=" * 60)

cou_folder = ORIGINAL / "COU"

for json_file in sorted(cou_folder.rglob("*_annotations.json")):

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = get_images(cou_folder)
    image_lookup = {p.name: p for p in images}

    image_records = data.get("images", [])
    annotations = data.get("annotations", [])

    matched = 0
    missing = []

    for record in image_records:
        filename = Path(record["file_name"]).name

        if filename in image_lookup:
            matched += 1
        else:
            missing.append(filename)

    print("\nFile:", json_file.name)
    print("Annotation image records:", len(image_records))
    print("Matching image files:", matched)
    print("Missing image files:", len(missing))
    print("Object annotations:", len(annotations))

    if missing:
        print("Missing examples:", missing[:5])

    print("Categories:")
    print([c["name"] for c in data.get("categories", [])])


# ==================================================
# 2. SUIM IMAGE AND MASK PAIR VERIFICATION
# ==================================================

print("\n" + "=" * 60)
print("2. SUIM IMAGE-MASK VERIFICATION")
print("=" * 60)

suim_folder = ORIGINAL / "SUIM"

for split in ["train_val", "TEST"]:

    image_folder = suim_folder / split / "images"
    mask_folder = suim_folder / split / "masks"

    rgb_images = get_images(image_folder)
    masks = get_images(mask_folder)

    image_stems = {p.stem for p in rgb_images}
    mask_stems = {p.stem for p in masks}

    matched = image_stems & mask_stems

    print("\nSplit:", split)
    print("RGB images:", len(rgb_images))
    print("Main masks:", len(masks))
    print("Matching pairs:", len(matched))
    print("Images without masks:", len(image_stems - mask_stems))
    print("Masks without images:", len(mask_stems - image_stems))


# ==================================================
# 3. UXO IMAGE AND LABEL VERIFICATION
# ==================================================

print("\n" + "=" * 60)
print("3. UXO IMAGE-LABEL VERIFICATION")
print("=" * 60)

uxo_folder = ORIGINAL / "UXO"

recordings = [
    p for p in uxo_folder.rglob("aris_polar")
    if p.is_dir()
]

total_labels = 0

for sonar_folder in sorted(recordings):

    recording = sonar_folder.parent
    gopro_folder = recording / "gopro"
    label_folder = recording / "labels"

    sonar_images = get_images(sonar_folder)
    gopro_images = get_images(gopro_folder)
    labels = list(label_folder.glob("*.json")) if label_folder.exists() else []

    sonar_stems = {p.stem for p in sonar_images}
    gopro_stems = {p.stem for p in gopro_images}
    label_stems = {p.stem for p in labels}

    print("\nRecording:", recording.name)
    print("Sonar images:", len(sonar_images))
    print("GoPro images:", len(gopro_images))
    print("JSON labels:", len(labels))

    print("Sonar-label filename matches:",
          len(sonar_stems & label_stems))

    print("GoPro-label filename matches:",
          len(gopro_stems & label_stems))

    print("Labels without matching sonar:",
          len(label_stems - sonar_stems))

    total_labels += len(labels)

    # Check one sample image's dimensions
    if sonar_images:
        with Image.open(sonar_images[0]) as im:
            print("Example sonar dimensions:", im.size)

    if gopro_images:
        with Image.open(gopro_images[0]) as im:
            print("Example GoPro dimensions:", im.size)

print("\nTotal UXO JSON labels:", total_labels)


# ==================================================
# 4. SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("IMAGE-ANNOTATION VERIFICATION COMPLETED")
print("=" * 60)
