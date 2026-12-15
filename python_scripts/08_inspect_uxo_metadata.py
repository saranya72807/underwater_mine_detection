
from pathlib import Path
import json
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

RECORDING = (
    ROOT / "original_datasets" / "UXO"
    / "uxo_samples" / "2023-09-20_180722"
)

print("=" * 60)
print("UXO ANNOTATION AND IMAGE METADATA")
print("=" * 60)

# Inspect three annotation files
for stem in ["0300", "0500", "0700"]:
    path = RECORDING / "labels" / f"{stem}.json"

    print(f"\nAnnotation: {path.name}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(json.dumps(data, indent=4))

# Inspect image dimensions
for folder, extension in [
    ("gopro", ".jpg"),
    ("aris_polar", ".png")
]:
    print(f"\nFolder: {folder}")

    for stem in ["0300", "0500", "0700"]:
        path = RECORDING / folder / f"{stem}{extension}"

        if path.exists():
            with Image.open(path) as img:
                print(
                    path.name,
                    "size:", img.size,
                    "format:", img.format,
                    "mode:", img.mode
                )
        else:
            print(path.name, "NOT FOUND")

# Look for metadata/documentation files
print("\nPossible documentation files:")

uxo_root = ROOT / "original_datasets" / "UXO"

for path in uxo_root.rglob("*"):
    if path.is_file() and (
        path.suffix.lower() in [".txt", ".yaml", ".yml", ".csv"]
        or "readme" in path.name.lower()
    ):
        print(path.relative_to(uxo_root))

print("\nINSPECTION COMPLETED")
