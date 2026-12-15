
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RECORDING = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
    / "2023-09-21_100927"
)

for folder_name in ["aris_polar", "gopro", "labels"]:
    folder = RECORDING / folder_name

    print("\n" + "=" * 55)
    print(f"FOLDER: {folder_name}")
    print("=" * 55)

    if not folder.exists():
        print("Folder not found!")
        continue

    files = sorted(
        folder.iterdir(),
        key=lambda p: p.name
    )

    # Display filenames near the missing annotation sequence
    selected = [
        p for p in files
        if p.is_file()
        and p.stem.isdigit()
        and 800 <= int(p.stem) <= 860
    ]

    print("Files found:", len(selected))

    for file in selected:
        print(file.name)

print("\nSEQUENCE INSPECTION COMPLETED")
