import json
from collections import Counter, defaultdict
from pathlib import Path


# ==================================================
# 1. PATHS & EXPECTED SCHEMA
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"

SPLIT_FILES = {
    "train": ANNOTATION_DIR / "uxo_train.json",
    "val": ANNOTATION_DIR / "uxo_val.json",
    "test": ANNOTATION_DIR / "uxo_test.json",
}

EXPECTED_CLASSES = {
    0: "100lbs_aircraft_bomb",
    1: "mortar_shell",
    2: "incindiary_grenade",
}


# ==================================================
# 2. LOAD & VALIDATE SPLIT JSONS
# ==================================================

def load_split(split_name: str, json_path: Path):
    if not json_path.exists():
        raise FileNotFoundError(f"[{split_name}] Missing JSON file: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"[{split_name}] Expected a JSON list, got {type(data).__name__}")

    return data


def audit_dataset():
    splits_data = {}
    for split_name, path in SPLIT_FILES.items():
        splits_data[split_name] = load_split(split_name, path)

    print("=" * 65)
    print("UXO ANNOTATION DATASET AUDIT")
    print("=" * 65)

    paths_per_split = {}
    recordings_per_split = {}
    missing_files_per_split = defaultdict(list)
    bad_bbox_per_split = defaultdict(list)
    class_mismatch_per_split = defaultdict(list)

    for split_name, records in splits_data.items():
        class_counts = Counter()
        rec_counts = Counter()
        seen_paths = Counter()

        for idx, item in enumerate(records):
            rel_path = item.get("image_path", "")
            seen_paths[rel_path] += 1

            recording = item.get("recording")
            if not recording and "/" in rel_path:
                parts = Path(rel_path).parts
                if "uxo_samples" in parts:
                    rec_idx = parts.index("uxo_samples") + 1
                    if rec_idx < len(parts):
                        recording = parts[rec_idx]
            recording = recording or "<unknown_recording>"
            rec_counts[recording] += 1

            class_id = item.get("class_id")
            class_name = item.get("class_name")
            class_counts[f"{class_id}:{class_name}"] += 1

            if class_id not in EXPECTED_CLASSES or EXPECTED_CLASSES[class_id] != class_name:
                class_mismatch_per_split[split_name].append(
                    (idx, rel_path, class_id, class_name)
                )

            img_full_path = PROJECT_ROOT / rel_path
            if not rel_path or not img_full_path.exists():
                missing_files_per_split[split_name].append((idx, rel_path))

            w = item.get("image_width")
            h = item.get("image_height")
            norm_box = item.get("bbox_normalized_xyxy")
            if (
                not isinstance(norm_box, list)
                or len(norm_box) != 4
                or not all(isinstance(v, (int, float)) for v in norm_box)
                or any(v < 0.0 or v > 1.0 for v in norm_box)
                or norm_box[2] <= norm_box[0]
                or norm_box[3] <= norm_box[1]
            ):
                bad_bbox_per_split[split_name].append((idx, rel_path, norm_box, w, h))

        paths_per_split[split_name] = set(seen_paths.keys())
        recordings_per_split[split_name] = set(rec_counts.keys())

        duplicates = {p: c for p, c in seen_paths.items() if c > 1}

        print(f"\n--- SPLIT: {split_name.upper()} ({len(records)} records) ---")
        print("Class balance:")
        for cls_label, cnt in sorted(class_counts.items()):
            pct = (cnt / len(records) * 100.0) if records else 0.0
            print(f"  {cls_label:<25}: {cnt:>5} ({pct:5.1f}%)")

        print(f"Recordings ({len(rec_counts)}):")
        for rec, cnt in sorted(rec_counts.items()):
            print(f"  {rec:<25}: {cnt:>5}")

        print(f"Missing image files : {len(missing_files_per_split[split_name])}")
        for idx, p in missing_files_per_split[split_name][:5]:
            print(f"    [idx {idx}] {p}")

        print(f"Duplicate image paths: {len(duplicates)}")
        for p, c in list(duplicates.items())[:5]:
            print(f"    {c}x -> {p}")

        print(f"Invalid/edge bboxes  : {len(bad_bbox_per_split[split_name])}")
        for idx, p, nb, w, h in bad_bbox_per_split[split_name][:5]:
            print(f"    [idx {idx}] {p} -> {nb} (wh={w}x{h})")

        print(f"Class ID/name issues : {len(class_mismatch_per_split[split_name])}")

    # ==================================================
    # 3. CROSS-SPLIT OVERLAP CHECKS
    # ==================================================

    print("\n" + "=" * 65)
    print("CROSS-SPLIT OVERLAP CHECKS")
    print("=" * 65)

    split_names = list(splits_data.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            shared_paths = paths_per_split[s1] & paths_per_split[s2]
            shared_recs = recordings_per_split[s1] & recordings_per_split[s2]
            print(f"\n{s1.upper()} vs {s2.upper()}:")
            print(f"  Shared image paths : {len(shared_paths)}")
            for p in sorted(shared_paths)[:5]:
                print(f"    {p}")
            print(f"  Shared recordings  : {len(shared_recs)}")
            for r in sorted(shared_recs):
                print(f"    {r}")

    print("\n" + "=" * 65)
    print("AUDIT COMPLETED.")
    print("=" * 65)


if __name__ == "__main__":
    audit_dataset()