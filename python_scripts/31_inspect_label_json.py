import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
PROCESSED_ANN_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"


def main():
    # 1. Find the first label JSON across recordings
    sample_label = None
    for rec_dir in sorted(UXO_SAMPLES_DIR.iterdir()):
        if not rec_dir.is_dir():
            continue
        labels_dir = rec_dir / "labels"
        if labels_dir.exists():
            json_files = sorted(labels_dir.glob("*.json"))
            if json_files:
                sample_label = json_files[0]
                break

    print("=== 1. SAMPLE PER-FRAME LABEL JSON ===")
    if sample_label is None:
        print("No label JSON files found under uxo_samples/*/labels.")
    else:
        print(f"File: {sample_label.relative_to(PROJECT_ROOT)}")
        with open(sample_label, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(json.dumps(data, indent=2)[:2000])

    # 2. Also inspect one record from processed_datasets/annotations/uxo_train.json
    train_json = PROCESSED_ANN_DIR / "uxo_train.json"
    print("\n=== 2. SAMPLE PROCESSED SPLIT RECORD (uxo_train.json) ===")
    if train_json.exists():
        with open(train_json, "r", encoding="utf-8") as f:
            train_records = json.load(f)
        if isinstance(train_records, list) and train_records:
            print(json.dumps(train_records[0], indent=2)[:2000])
        elif isinstance(train_records, dict):
            print("Top-level keys:", list(train_records.keys()))
            print(json.dumps(train_records, indent=2)[:2000])
    else:
        print(f"Not found: {train_json}")


if __name__ == "__main__":
    main()