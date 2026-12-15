
from pathlib import Path
import json
from PIL import Image
from collections import Counter


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

UXO_ROOT = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "processed_datasets"
    / "annotations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "uxo_rgb_annotations.json"


# ==================================================
# 2. SETTINGS
# ==================================================

# Official UXO annotation convention:
# GoPro annotation coordinates are multiplied by 3.

RGB_SCALE = 3

CLASS_MAPPING = {
    "100lbs_aircraft_bomb": 0,
    "mortar_shell": 1,
    "incindiary_grenade": 2
}

CLASS_NAMES = {
    value: key
    for key, value in CLASS_MAPPING.items()
}


# ==================================================
# 3. DATASET PROCESSING
# ==================================================

dataset_records = []

class_counts = Counter()

total_json = 0
valid_records = 0
skipped_records = 0

print("=" * 60)
print("FASTVIT UXO RGB ANNOTATION PREPARATION")
print("=" * 60)


for recording_dir in sorted(UXO_ROOT.iterdir()):

    if not recording_dir.is_dir():
        continue

    rgb_dir = recording_dir / "gopro"
    labels_dir = recording_dir / "labels"

    if not rgb_dir.exists() or not labels_dir.exists():
        continue

    print(f"\nProcessing: {recording_dir.name}")

    json_files = sorted(labels_dir.glob("*.json"))

    recording_valid = 0

    for json_path in json_files:

        total_json += 1

        frame_number = json_path.stem
        image_path = rgb_dir / f"{frame_number}.jpg"

        # ------------------------------------------
        # Check matching RGB image
        # ------------------------------------------

        if not image_path.exists():
            skipped_records += 1
            continue

        # ------------------------------------------
        # Read annotation
        # ------------------------------------------

        try:
            with open(
                json_path,
                "r",
                encoding="utf-8"
            ) as file:
                annotation = json.load(file)

            object_class = annotation["class"]

            if object_class not in CLASS_MAPPING:
                skipped_records += 1
                continue

            # Original coordinates
            x_min = float(annotation["x_min"])
            y_min = float(annotation["y_min"])
            x_max = float(annotation["x_max"])
            y_max = float(annotation["y_max"])

            # --------------------------------------
            # Apply RGB coordinate correction
            # --------------------------------------

            x_min *= RGB_SCALE
            y_min *= RGB_SCALE
            x_max *= RGB_SCALE
            y_max *= RGB_SCALE

            # --------------------------------------
            # Read image dimensions
            # --------------------------------------

            with Image.open(image_path) as image:
                image_width, image_height = image.size

            # --------------------------------------
            # Validate bounding box
            # --------------------------------------

            if not (
                0 <= x_min < x_max <= image_width
                and
                0 <= y_min < y_max <= image_height
            ):
                print(
                    f"Invalid bounding box: "
                    f"{recording_dir.name}/{frame_number}"
                )
                skipped_records += 1
                continue

            # --------------------------------------
            # Normalize bounding box
            # --------------------------------------

            normalized_box = [
                x_min / image_width,
                y_min / image_height,
                x_max / image_width,
                y_max / image_height
            ]

            # --------------------------------------
            # Store dataset record
            # --------------------------------------

            record = {
                "image_path": str(
                    image_path.relative_to(PROJECT_ROOT)
                ).replace("\\", "/"),

                "recording": recording_dir.name,

                "frame": frame_number,

                "image_width": image_width,

                "image_height": image_height,

                "class_name": object_class,

                "class_id": CLASS_MAPPING[object_class],

                "bbox_xyxy": [
                    x_min,
                    y_min,
                    x_max,
                    y_max
                ],

                "bbox_normalized_xyxy": normalized_box
            }

            dataset_records.append(record)

            class_counts[object_class] += 1

            valid_records += 1
            recording_valid += 1

        except (
            KeyError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
            OSError
        ) as error:

            print(
                f"Skipped {json_path.name}: {error}"
            )

            skipped_records += 1

    print(
        "Valid annotations in recording:",
        recording_valid
    )


# ==================================================
# 4. SAVE ANNOTATION FILE
# ==================================================

output_data = {
    "dataset_name": "UXO RGB",

    "model": "FastViT",

    "coordinate_scale": RGB_SCALE,

    "bbox_format": "xyxy",

    "class_mapping": CLASS_MAPPING,

    "class_names": CLASS_NAMES,

    "total_records": valid_records,

    "annotations": dataset_records
}

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        output_data,
        file,
        indent=4
    )


# ==================================================
# 5. FINAL REPORT
# ==================================================

print("\n" + "=" * 60)
print("DATASET PREPARATION REPORT")
print("=" * 60)

print("Total JSON files:", total_json)

print("Valid RGB annotations:", valid_records)

print("Skipped annotations:", skipped_records)

print("\nCLASS DISTRIBUTION")
print("-" * 40)

for class_name, count in sorted(class_counts.items()):
    print(f"{class_name}: {count}")

print("\nClass ID mapping:")

for class_id, class_name in CLASS_NAMES.items():
    print(f"{class_id}: {class_name}")

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nAnnotation preparation completed!")
