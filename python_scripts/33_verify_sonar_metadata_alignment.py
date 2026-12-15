import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
PROCESSED_ANN_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"

RECORDINGS = [
    "2023-09-20_180722",
    "2023-09-21_100927",
    "2023-09-21_105856",
    "2023-09-21_123500",
    "2023-09-21_124735",
]


def load_csv_frame_ids(csv_path: Path, candidate_cols: list[str]):
    if not csv_path.exists():
        return None, None, set()

    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        chosen_col = None
        for col in candidate_cols:
            if col in headers:
                chosen_col = col
                break

        if chosen_col is None:
            return headers, None, set()

        ids = set()
        for row in reader:
            raw_val = (row.get(chosen_col) or "").strip()
            if not raw_val:
                continue
            # Normalize numeric IDs like "139" or "0139" to integer and zero-padded 4-digit string
            try:
                num = int(float(raw_val))
                ids.add(f"{num:04d}")
            except ValueError:
                ids.add(raw_val)

        return headers, chosen_col, ids


def collect_folder_stems(folder: Path, ext: str):
    if not folder.exists():
        return set()
    stems = set()
    for p in folder.glob(f"*{ext}"):
        try:
            stems.add(f"{int(p.stem):04d}")
        except ValueError:
            stems.add(p.stem)
    return stems


def load_annotated_frames_by_recording():
    by_rec = {rec: set() for rec in RECORDINGS}
    split_files = ["uxo_train.json", "uxo_val.json", "uxo_test.json"]

    for fname in split_files:
        fpath = PROCESSED_ANN_DIR / fname
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list):
            continue
        for item in records:
            rec = item.get("recording")
            frame_val = str(item.get("frame", "")).strip()
            if rec in by_rec and frame_val:
                try:
                    by_rec[rec].add(f"{int(frame_val):04d}")
                except ValueError:
                    by_rec[rec].add(frame_val)
    return by_rec


def main():
    print("=" * 75)
    print("ARIS_FRAME_META.CSV & GANTRY.CSV ALIGNMENT VERIFICATION")
    print("=" * 75)

    annotated_by_rec = load_annotated_frames_by_recording()
    meta_headers_per_rec = {}
    gantry_headers_per_rec = {}

    for rec in RECORDINGS:
        rec_dir = UXO_SAMPLES_DIR / rec
        meta_csv = rec_dir / "aris_frame_meta.csv"
        gantry_csv = rec_dir / "gantry.csv"

        gopro_ids = collect_folder_stems(rec_dir / "gopro", ".jpg")
        polar_ids = collect_folder_stems(rec_dir / "aris_polar", ".png")
        raw_ids = collect_folder_stems(rec_dir / "aris_raw", ".pgm")
        label_ids = collect_folder_stems(rec_dir / "labels", ".json")
        split_ids = annotated_by_rec[rec]

        m_headers, m_col, m_ids = load_csv_frame_ids(
            meta_csv, ["FrameIndex", "SourceFrame", "frame_idx", "frame"]
        )
        g_headers, g_col, g_ids = load_csv_frame_ids(
            gantry_csv, ["aris_frame_idx", "frame_idx", "FrameIndex", "frame"]
        )

        meta_headers_per_rec[rec] = m_headers
        gantry_headers_per_rec[rec] = g_headers

        print(f"\nRecording: {rec}")
        print(f"  Frames  -> gopro={len(gopro_ids)} | polar={len(polar_ids)} | raw={len(raw_ids)} | labels={len(label_ids)} | split_records={len(split_ids)}")

        # Check aris_frame_meta.csv
        if not meta_csv.exists():
            print("  aris_frame_meta.csv : MISSING")
        else:
            missing_in_meta = sorted(split_ids - m_ids)
            print(
                f"  aris_frame_meta.csv : rows_with_id={len(m_ids)} (col='{m_col}') | "
                f"missing_split_frames={len(missing_in_meta)}"
                + (f" -> sample={missing_in_meta[:5]}" if missing_in_meta else "")
            )

        # Check gantry.csv
        if not gantry_csv.exists():
            print("  gantry.csv          : MISSING")
        else:
            missing_in_gantry = sorted(split_ids - g_ids)
            print(
                f"  gantry.csv          : rows_with_id={len(g_ids)} (col='{g_col}') | "
                f"missing_split_frames={len(missing_in_gantry)}"
                + (f" -> sample={missing_in_gantry[:5]}" if missing_in_gantry else "")
            )

    # Check header consistency across recordings
    print("\n--- SCHEMA CONSISTENCY ACROSS 5 RECORDINGS ---")
    ref_rec = RECORDINGS[0]
    ref_m = meta_headers_per_rec.get(ref_rec)
    ref_g = gantry_headers_per_rec.get(ref_rec)

    for rec in RECORDINGS[1:]:
        m_match = (meta_headers_per_rec.get(rec) == ref_m)
        g_match = (gantry_headers_per_rec.get(rec) == ref_g)
        print(f"  {rec}: meta_headers_match={m_match} | gantry_headers_match={g_match}")

    print("\n" + "=" * 75)
    print("VERIFICATION COMPLETED.")
    print("=" * 75)


if __name__ == "__main__":
    main()