
from pathlib import Path
from collections import Counter

PROJECT = Path(__file__).resolve().parent.parent

DATASETS = {
    "COU": PROJECT / "original_datasets" / "COU" / "coco",
    "SUIM": PROJECT / "original_datasets" / "SUIM",
    "UXO": PROJECT / "original_datasets" / "UXO" / "uxo_samples"
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

ANNOTATION_EXTENSIONS = {
    ".json", ".txt", ".xml", ".csv", ".yaml", ".yml"
}

for name, folder in DATASETS.items():

    print("\n" + "=" * 55)
    print("DATASET:", name)
    print("=" * 55)

    if not folder.exists():
        print("ERROR: Folder not found:", folder)
        continue

    files = [p for p in folder.rglob("*") if p.is_file()]

    images = [
        p for p in files
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    annotations = [
        p for p in files
        if p.suffix.lower() in ANNOTATION_EXTENSIONS
    ]

    print("Total files:", len(files))
    print("Total images:", len(images))
    print("Annotation files:", len(annotations))

    print("\nImage formats:")
    print(Counter(p.suffix.lower() for p in images))

    print("\nFirst 10 image paths:")
    for img in images[:10]:
        print(img.relative_to(folder))

    print("\nAnnotation files:")
    for ann in annotations[:15]:
        print(ann.relative_to(folder))

print("\nALL DATASETS INSPECTED!")
