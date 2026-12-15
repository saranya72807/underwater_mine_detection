import csv
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REC_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples" / "2023-09-20_180722"


def main():
    # 1. Check aris_polar image dimensions
    polar_files = sorted((REC_DIR / "aris_polar").glob("*.png"))
    print("=== 1. ARIS_POLAR IMAGE INFO ===")
    print(f"Count in sample recording: {len(polar_files)}")
    if polar_files:
        img = cv2.imread(str(polar_files[0]), cv2.IMREAD_UNCHANGED)
        if img is not None:
            print(f"First image ({polar_files[0].name}) shape: {img.shape}, dtype: {img.dtype}")

    # 2. Preview aris_file_meta.yaml
    yaml_path = REC_DIR / "aris_file_meta.yaml"
    print("\n=== 2. ARIS_FILE_META.YAML ===")
    if yaml_path.exists():
        print(yaml_path.read_text(encoding="utf-8", errors="replace")[:1500])
    else:
        print("Not found.")

    # 3. Preview aris_frame_meta.csv headers and first row
    frame_csv = REC_DIR / "aris_frame_meta.csv"
    print("\n=== 3. ARIS_FRAME_META.CSV ===")
    if frame_csv.exists():
        with open(frame_csv, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            rows = [next(reader, None), next(reader, None)]
        for r in rows:
            print(" ", r)
    else:
        print("Not found.")

    # 4. Preview gantry.csv headers and first row
    gantry_csv = REC_DIR / "gantry.csv"
    print("\n=== 4. GANTRY.CSV ===")
    if gantry_csv.exists():
        with open(gantry_csv, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            rows = [next(reader, None), next(reader, None)]
        for r in rows:
            print(" ", r)
    else:
        print("Not found.")


if __name__ == "__main__":
    main()