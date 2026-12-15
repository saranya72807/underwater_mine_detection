import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TURBIDITY_JSON = RESULTS_DIR / "rgb_sonar_fusion_turbidity_results.json"
SUMMARY_JSON = RESULTS_DIR / "recording_class_gantry_sonar_summary.json"
HELDOUT_JSON = RESULTS_DIR / "fastvit_sonar_heldout_2023-09-21_124735.json"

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
# 2. PLOT 1: TURBIDITY DEGRADATION & FUSION CURVE
# ==================================================

def plot_turbidity_fusion(out_path: Path):
    if not TURBIDITY_JSON.exists():
        print(f"Skip turbidity plot: missing {TURBIDITY_JSON}", flush=True)
        return

    with open(TURBIDITY_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    by_turb = data.get("results_by_turbidity", {})
    levels = ["clean", "light_turbidity", "moderate_turbidity", "heavy_turbidity"]
    labels = ["Clean", "Light\nTurbidity", "Moderate\nTurbidity", "Heavy\nTurbidity"]

    rgb_acc = [by_turb[k]["rgb_only_acc"] for k in levels if k in by_turb]
    sonar_acc = [by_turb[k]["sonar_only_acc"] for k in levels if k in by_turb]
    fused_acc = [by_turb[k]["fused_acc"] for k in levels if k in by_turb]
    x_labels = [lbl for k, lbl in zip(levels, labels) if k in by_turb]

    x = np.arange(len(x_labels))
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)

    ax.plot(x, rgb_acc, marker="o", linewidth=2.2, label="RGB-Only (FastViT-T8)")
    ax.plot(x, sonar_acc, marker="s", linewidth=2.2, linestyle="--", label="SONAR Polar-Only (FastViT-T8)")
    ax.plot(x, fused_acc, marker="^", linewidth=2.4, label="Late Fusion (alpha=0.50)")

    for i, val in enumerate(rgb_acc):
        ax.annotate(f"{val:.2f}%", (x[i], val), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5)
    for i, val in enumerate(fused_acc):
        ax.annotate(f"{val:.2f}%", (x[i], val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)

    ax.set_title("Classification Accuracy Across Simulated RGB Turbidity Levels")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


# ==================================================
# 3. PLOT 2: GANTRY TRAJECTORIES & RECORDING CLASSES
# ==================================================

def plot_gantry_trajectories(out_path: Path):
    summary_data = {}
    if SUMMARY_JSON.exists():
        with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
            summary_data = json.load(f)

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=300)
    plotted_any = False

    for rec in RECORDINGS:
        gantry_csv = UXO_SAMPLES_DIR / rec / "gantry.csv"
        if not gantry_csv.exists():
            continue

        xs, ys = [], []
        with open(gantry_csv, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    x_val = float(row.get("x", ""))
                    y_val = float(row.get("y", ""))
                    if np.isfinite(x_val) and np.isfinite(y_val):
                        xs.append(x_val)
                        ys.append(y_val)
                except ValueError:
                    continue

        if xs and ys:
            plotted_any = True
            rec_info = summary_data.get(rec, {})
            cls_counts = rec_info.get("class_counts", {})
            dominant_cls = max(cls_counts.items(), key=lambda kv: kv[1])[0] if cls_counts else "single_class"
            ax.plot(xs, ys, marker=".", markersize=2.5, linewidth=1.4, label=f"{rec} ({dominant_cls})")

    if not plotted_any:
        plt.close(fig)
        print("Skip gantry plot: no gantry.csv files found.", flush=True)
        return

    ax.set_title("Gantry Sweep Trajectories (X vs. Y) Across Single-Class Recordings")
    ax.set_xlabel("Gantry X Position (m)")
    ax.set_ylabel("Gantry Y Position (m)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best", frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


# ==================================================
# 4. PLOT 3: HELD-OUT RECORDING SUMMARY CARD
# ==================================================

def plot_heldout_summary(out_path: Path):
    if not HELDOUT_JSON.exists():
        print(f"Skip held-out plot: missing {HELDOUT_JSON}", flush=True)
        return

    with open(HELDOUT_JSON, "r", encoding="utf-8") as f:
        h = json.load(f)

    rec_name = h.get("held_out_recording", "2023-09-21_124735")
    val_acc = h.get("best_val_acc", 100.0)
    test_acc = h.get("unseen_test_acc", 55.36)
    per_class = h.get("per_class_unseen_test", {})

    ig_info = per_class.get("incindiary_grenade", {})
    correct = ig_info.get("correct", 93)
    total = ig_info.get("total", 168)
    misclassified = max(0, total - correct)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.0), dpi=300)

    # Left panel: Validation vs Unseen Held-Out Accuracy
    splits = ["Seen Val Split\n(4 recordings)", f"Unseen Test\n({rec_name})"]
    accs = [val_acc, test_acc]
    bars = ax1.bar(splits, accs, width=0.5)
    for bar, val in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val:.2f}%", ha="center", fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("SONAR Held-Out Domain Shift")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    # Right panel: Correct vs Misclassified on Held-Out Recording
    outcomes = [f"Correct\n({correct})", f"Misclassified\n({misclassified})"]
    counts = [correct, misclassified]
    bars2 = ax2.bar(outcomes, counts, width=0.5)
    for bar, cnt in zip(bars2, counts):
        pct = (cnt / max(total, 1)) * 100.0
        ax2.text(bar.get_x() + bar.get_width() / 2.0, cnt + 3.0, f"{cnt}\n({pct:.1f}%)", ha="center", fontsize=8.5)
    ax2.set_ylim(0, max(total, 1) * 1.22)
    ax2.set_ylabel("Frame Count")
    ax2.set_title(f"Unseen Frames: {rec_name}")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


def main():
    print("=" * 68, flush=True)
    print("GENERATING HIGH-RESOLUTION PROJECT REPORT FIGURES", flush=True)
    print("=" * 68, flush=True)

    plot_turbidity_fusion(FIGURES_DIR / "fig1_turbidity_fusion_curve.png")
    plot_gantry_trajectories(FIGURES_DIR / "fig2_gantry_trajectories_xy.png")
    plot_heldout_summary(FIGURES_DIR / "fig3_sonar_heldout_shift.png")

    print("=" * 68, flush=True)
    print(f"Figures saved in: {FIGURES_DIR}", flush=True)
    print("=" * 68, flush=True)


if __name__ == "__main__":
    main()