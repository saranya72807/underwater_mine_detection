import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
ANN_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RECORDINGS = [
    "2023-09-20_180722",
    "2023-09-21_100927",
    "2023-09-21_105856",
    "2023-09-21_123500",
    "2023-09-21_124735",
]

CLASS_NAMES = [
    "100lbs_aircraft_bomb",
    "mortar_shell",
    "incindiary_grenade",
]


# ==================================================
# 2. HELPERS
# ==================================================

def norm_frame_id(raw_val) -> str:
    s = str(raw_val).strip()
    try:
        return f"{int(float(s)):04d}"
    except ValueError:
        return s


def to_float(val):
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return None
    try:
        num = float(s)
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def summarize_numeric(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": round(min(values), 4),
        "mean": round(sum(values) / len(values), 4),
        "max": round(max(values), 4),
    }


def load_annotated_records_by_recording() -> dict[str, list[dict]]:
    by_rec = {rec: [] for rec in RECORDINGS}
    seen_keys = set()

    for fname in ["uxo_train.json", "uxo_val.json", "uxo_test.json"]:
        fpath = ANN_DIR / fname
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list):
            continue

        for item in records:
            rec = str(item.get("recording", "")).strip()
            frame_norm = norm_frame_id(item.get("frame", ""))
            if rec not in by_rec or not frame_norm:
                continue

            key = (rec, frame_norm)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            cls_name = item.get("class_name")
            cls_id = item.get("class_id")
            if not cls_name and isinstance(cls_id, int) and 0 <= cls_id < len(CLASS_NAMES):
                cls_name = CLASS_NAMES[cls_id]

            by_rec[rec].append({
                "frame": frame_norm,
                "class_name": cls_name or "unknown",
            })

    return by_rec


def load_gantry_by_frame(gantry_csv: Path) -> dict[str, dict[str, float]]:
    out = {}
    if not gantry_csv.exists():
        return out

    with open(gantry_csv, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = norm_frame_id(row.get("aris_frame_idx", row.get("frame_idx", "")))
            if not fid:
                continue
            x = to_float(row.get("x"))
            y = to_float(row.get("y"))
            z = to_float(row.get("z"))
            out[fid] = {"x": x, "y": y, "z": z}
    return out


def load_meta_by_frame(meta_csv: Path) -> dict[str, dict[str, float]]:
    out = {}
    if not meta_csv.exists():
        return out

    with open(meta_csv, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = norm_frame_id(row.get("FrameIndex", row.get("SourceFrame", "")))
            if not fid:
                continue
            out[fid] = {
                "WindowStart": to_float(row.get("WindowStart")),
                "WindowLength": to_float(row.get("WindowLength")),
                "TargetRange": to_float(row.get("TargetRange")),
            }
    return out


# ==================================================
# 3. MAIN SUMMARY
# ==================================================

def main():
    ann_by_rec = load_annotated_records_by_recording()
    full_summary = {}

    print("=" * 78)
    print("PER-RECORDING CLASS COUNTS, GANTRY (X, Y, Z) & SONAR RANGE SUMMARY")
    print("=" * 78)

    for rec in RECORDINGS:
        rec_dir = UXO_SAMPLES_DIR / rec
        ann_items = ann_by_rec[rec]
        ann_frames = {x["frame"] for x in ann_items}

        class_counts = Counter(x["class_name"] for x in ann_items)
        gantry_map = load_gantry_by_frame(rec_dir / "gantry.csv")
        meta_map = load_meta_by_frame(rec_dir / "aris_frame_meta.csv")

        xs, ys, zs = [], [], []
        win_starts, win_lengths, target_ranges = [], [], []

        for fid in sorted(ann_frames):
            g = gantry_map.get(fid)
            if g:
                if g["x"] is not None:
                    xs.append(g["x"])
                if g["y"] is not None:
                    ys.append(g["y"])
                if g["z"] is not None:
                    zs.append(g["z"])

            m = meta_map.get(fid)
            if m:
                if m["WindowStart"] is not None:
                    win_starts.append(m["WindowStart"])
                if m["WindowLength"] is not None:
                    win_lengths.append(m["WindowLength"])
                if m["TargetRange"] is not None:
                    target_ranges.append(m["TargetRange"])

        rec_report = {
            "annotated_frames": len(ann_items),
            "class_counts": {c: class_counts.get(c, 0) for c in CLASS_NAMES},
            "gantry": {
                "x": summarize_numeric(xs),
                "y": summarize_numeric(ys),
                "z": summarize_numeric(zs),
            },
            "sonar_range": {
                "WindowStart_m": summarize_numeric(win_starts),
                "WindowLength_m": summarize_numeric(win_lengths),
                "TargetRange": summarize_numeric(target_ranges),
            },
        }
        full_summary[rec] = rec_report

        print(f"\nRecording: {rec} (annotated_frames={len(ann_items)})")
        print("  Class counts :", {c: class_counts.get(c, 0) for c in CLASS_NAMES})
        print(
            f"  Gantry X (m) : min={rec_report['gantry']['x']['min']} | "
            f"mean={rec_report['gantry']['x']['mean']} | max={rec_report['gantry']['x']['max']}"
        )
        print(
            f"  Gantry Y (m) : min={rec_report['gantry']['y']['min']} | "
            f"mean={rec_report['gantry']['y']['mean']} | max={rec_report['gantry']['y']['max']}"
        )
        print(
            f"  Gantry Z (m) : min={rec_report['gantry']['z']['min']} | "
            f"mean={rec_report['gantry']['z']['mean']} | max={rec_report['gantry']['z']['max']}"
        )
        print(
            f"  WindowStart  : min={rec_report['sonar_range']['WindowStart_m']['min']} | "
            f"mean={rec_report['sonar_range']['WindowStart_m']['mean']} | max={rec_report['sonar_range']['WindowStart_m']['max']}"
        )
        print(
            f"  WindowLength : min={rec_report['sonar_range']['WindowLength_m']['min']} | "
            f"mean={rec_report['sonar_range']['WindowLength_m']['mean']} | max={rec_report['sonar_range']['WindowLength_m']['max']}"
        )
        print(
            f"  TargetRange  : min={rec_report['sonar_range']['TargetRange']['min']} | "
            f"mean={rec_report['sonar_range']['TargetRange']['mean']} | max={rec_report['sonar_range']['TargetRange']['max']}"
        )

    out_json = RESULTS_DIR / "recording_class_gantry_sonar_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print("\n" + "=" * 78)
    print(f"Summary saved to: {out_json}")
    print("=" * 78)


if __name__ == "__main__":
    main()