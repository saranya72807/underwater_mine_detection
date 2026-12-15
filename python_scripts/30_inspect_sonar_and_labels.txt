import json
from collections import Counter
from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
LABELS_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "labels"
PROCESSED_DIR = PROJECT_ROOT / "processed_datasets"


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def summarize_folder(folder_path: Path, max_sample_names: int = 8):
    if not folder_path.exists():
        return {
            "exists": False,
            "total_files": 0,
            "extensions": {},
            "samples": [],
        }

    ext_counts = Counter()
    all_files = []

    for p in sorted(folder_path.rglob("*")):
        if p.is_file():
            ext = p.suffix.lower() if p.suffix else "<no_ext>"
            ext_counts[ext] += 1
            all_files.append(p.relative_to(folder_path).as_posix())

    return {
        "exists": True,
        "total_files": len(all_files),
        "extensions": dict(sorted(ext_counts.items())),
        "samples": all_files[:max_sample_names],
    }


def preview_label_file(file_path: Path):
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return f"JSON list (len={len(data)}), first item: {str(data[0])[:220]}" if data else "JSON empty list"
            if isinstance(data, dict):
                return f"JSON dict (keys={list(data.keys())[:8]}), preview: {str(data)[:220]}"
            return f"JSON {type(data).__name__}: {str(data)[:220]}"
        except Exception as exc:
            return f"JSON read error: {exc}"

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.rstrip("\n") for line in f.readlines()[:6]]
        return f"Text/other (first {len(lines)} lines): " + " | ".join(lines)[:220]
    except Exception as exc:
        return f"Read error: {exc}"


# ==================================================
# 3. MAIN INSPECTION
# ==================================================

def main():
    print("=" * 70)
    print("ARIS SONAR & LABELS STRUCTURE INSPECTION")
    print("=" * 70)
    print(f"Project root   : {PROJECT_ROOT}")
    print(f"UXO samples dir: {UXO_SAMPLES_DIR} (exists={UXO_SAMPLES_DIR.exists()})")
    print(f"Labels dir     : {LABELS_DIR} (exists={LABELS_DIR.exists()})")
    print(f"Processed dir  : {PROCESSED_DIR} (exists={PROCESSED_DIR.exists()})")

    # 1. Inspect top-level labels folder
    print("\n--- 1. TOP-LEVEL LABELS FOLDER ---")
    lbl_summary = summarize_folder(LABELS_DIR, max_sample_names=12)
    print(f"Exists      : {lbl_summary['exists']}")
    print(f"Total files : {lbl_summary['total_files']}")
    print(f"Extensions  : {lbl_summary['extensions']}")
    for s in lbl_summary["samples"]:
        print(f"  - {s}")

    if LABELS_DIR.exists():
        sample_label_files = [p for p in sorted(LABELS_DIR.rglob("*")) if p.is_file()][:5]
        for lf in sample_label_files:
            print(f"\nPreview [{lf.relative_to(LABELS_DIR).as_posix()}]:")
            print(" ", preview_label_file(lf))

    # 2. Check if any annotation/JSON/CSV files exist anywhere under original_datasets/UXO
    uxo_root = PROJECT_ROOT / "original_datasets" / "UXO"
    if uxo_root.exists():
        meta_files = [
            p.relative_to(uxo_root).as_posix()
            for p in sorted(uxo_root.rglob("*"))
            if p.is_file() and p.suffix.lower() in {".json", ".csv", ".txt", ".xml", ".yaml", ".yml"}
        ]
        print(f"\n--- 2. ANNOTATION / METADATA FILES UNDER original_datasets/UXO ({len(meta_files)}) ---")
        for mf in meta_files[:20]:
            print(f"  - {mf}")
        if len(meta_files) > 20:
            print(f"  ... ({len(meta_files) - 20} more)")

    # 3. Inspect each recording under uxo_samples
    print("\n--- 3. PER-RECORDING SONAR & GOPRO FOLDERS ---")
    if not UXO_SAMPLES_DIR.exists():
        print("uxo_samples directory not found.")
    else:
        recordings = sorted([d for d in UXO_SAMPLES_DIR.iterdir() if d.is_dir()])
        print(f"Found {len(recordings)} recording directories:")

        for rec_dir in recordings:
            gopro_info = summarize_folder(rec_dir / "gopro", max_sample_names=3)
            polar_info = summarize_folder(rec_dir / "aris_polar", max_sample_names=4)
            raw_info = summarize_folder(rec_dir / "aris_raw", max_sample_names=4)

            # Check for any other subfolders in recording
            other_dirs = sorted([
                d.name for d in rec_dir.iterdir()
                if d.is_dir() and d.name not in {"gopro", "aris_polar", "aris_raw"}
            ])

            print(f"\nRecording: {rec_dir.name}")
            if other_dirs:
                print(f"  Other dirs : {other_dirs}")
            print(f"  gopro      : {gopro_info['total_files']} files | ext={gopro_info['extensions']} | samples={gopro_info['samples']}")
            print(f"  aris_polar : {polar_info['total_files']} files | ext={polar_info['extensions']} | samples={polar_info['samples']}")
            print(f"  aris_raw   : {raw_info['total_files']} files | ext={raw_info['extensions']} | samples={raw_info['samples']}")

    # 4. List files inside processed_datasets
    print("\n--- 4. PROCESSED DATASETS CONTENTS ---")
    proc_summary = summarize_folder(PROCESSED_DIR, max_sample_names=30)
    print(f"Exists      : {proc_summary['exists']}")
    print(f"Total files : {proc_summary['total_files']}")
    for s in proc_summary["samples"]:
        print(f"  - {s}")

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETED.")
    print("=" * 70)


if __name__ == "__main__":
    main()