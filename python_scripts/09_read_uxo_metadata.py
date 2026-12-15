
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent.parent

RECORDING = (
    ROOT / "original_datasets" / "UXO"
    / "uxo_samples" / "2023-09-20_180722"
)

FILES = [
    "notes.txt",
    "aris_file_meta.yaml",
    "aris_frame_meta.csv",
    "gantry.csv"
]

for filename in FILES:
    path = RECORDING / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    if not path.exists():
        print("File not found.")
        continue

    if path.suffix.lower() == ".csv":
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                reader = csv.reader(f)

                for index, row in enumerate(reader):
                    print(row)

                    if index >= 10:
                        print("... remaining rows not displayed")
                        break

        except Exception as error:
            print("Could not read CSV:", error)

    else:
        try:
            content = path.read_text(
                encoding="utf-8",
                errors="replace"
            )
            print(content[:8000])

            if len(content) > 8000:
                print("\n... remaining content not displayed")

        except Exception as error:
            print("Could not read file:", error)

print("\nMETADATA INSPECTION COMPLETED")
