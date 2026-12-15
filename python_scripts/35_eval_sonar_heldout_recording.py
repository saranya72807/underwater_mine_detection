import json
import random
import time
from collections import Counter
from pathlib import Path
import cv2
import timm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
ANN_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Hold out one recording completely for unseen testing
# Options:
#   "2023-09-20_180722", "2023-09-21_100927", "2023-09-21_105856",
#   "2023-09-21_123500", "2023-09-21_124735"
HELD_OUT_RECORDING = "2023-09-21_124735"
VAL_FRACTION_OF_TRAIN_POOL = 0.15

MODEL_NAME = "fastvit_t8.apple_in1k"
IMAGE_SIZE = 192
NUM_CLASSES = 3
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
LOG_EVERY_N_BATCHES = 25
SEED = 42

CLASS_NAMES = [
    "100lbs_aircraft_bomb",
    "mortar_shell",
    "incindiary_grenade",
]


# ==================================================
# 2. DATA LOADING & HELD-OUT SPLIT
# ==================================================

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_polar_path(record: dict) -> Path:
    rec = str(record["recording"]).strip()
    frame_raw = str(record["frame"]).strip()
    try:
        frame_str = f"{int(frame_raw):04d}"
    except ValueError:
        frame_str = frame_raw

    polar_dir = UXO_SAMPLES_DIR / rec / "aris_polar"
    candidate_4 = polar_dir / f"{frame_str}.png"
    if candidate_4.exists():
        return candidate_4

    candidate_raw = polar_dir / f"{frame_raw}.png"
    if candidate_raw.exists():
        return candidate_raw

    return candidate_4


def load_all_valid_sonar_items():
    split_files = ["uxo_train.json", "uxo_val.json", "uxo_test.json"]
    seen_keys = set()
    items = []
    missing = 0

    for fname in split_files:
        fpath = ANN_DIR / fname
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list):
            continue

        for rec in records:
            recording = str(rec.get("recording", "")).strip()
            frame_raw = str(rec.get("frame", "")).strip()
            try:
                frame_norm = f"{int(frame_raw):04d}"
            except ValueError:
                frame_norm = frame_raw

            dedup_key = (recording, frame_norm)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            cls_id = rec.get("class_id")
            if cls_id is None and rec.get("class_name") in CLASS_NAMES:
                cls_id = CLASS_NAMES.index(rec["class_name"])
            if cls_id is None:
                continue

            polar_path = resolve_polar_path(rec)
            if not polar_path.exists():
                missing += 1
                continue

            items.append({
                "recording": recording,
                "frame": frame_norm,
                "polar_path": polar_path,
                "class_id": int(cls_id),
                "class_name": CLASS_NAMES[int(cls_id)] if 0 <= int(cls_id) < len(CLASS_NAMES) else str(cls_id),
            })

    if missing > 0:
        print(f"Warning: skipped {missing} records with missing aris_polar files.", flush=True)
    return items


def build_heldout_splits(items: list[dict], held_out_rec: str, val_frac: float, seed: int):
    test_items = [x for x in items if x["recording"] == held_out_rec]
    train_pool = [x for x in items if x["recording"] != held_out_rec]

    if not test_items:
        available_recs = sorted({x["recording"] for x in items})
        raise ValueError(
            f"No samples found for HELD_OUT_RECORDING='{held_out_rec}'. "
            f"Available recordings: {available_recs}"
        )

    rng = random.Random(seed)
    shuffled = list(train_pool)
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * val_frac)))
    val_items = shuffled[:val_count]
    train_items = shuffled[val_count:]

    return train_items, val_items, test_items


def preprocess_sonar_polar(png_path: Path, size: int = IMAGE_SIZE) -> torch.Tensor:
    gray = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Unable to read SONAR polar image: {png_path}")

    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)

    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


class HeldOutSonarDataset(Dataset):
    def __init__(self, entries: list[dict], augment: bool = False):
        self.entries = entries
        self.augment = augment

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx: int):
        item = self.entries[idx]
        x = preprocess_sonar_polar(item["polar_path"], IMAGE_SIZE)
        if self.augment and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
        return x, torch.tensor(item["class_id"], dtype=torch.long)


# ==================================================
# 3. TRAINING & EVALUATION
# ==================================================

def run_epoch(model, loader, criterion, device, optimizer=None, epoch_num=None, total_epochs=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if is_train and (batch_idx % LOG_EVERY_N_BATCHES == 0 or batch_idx == len(loader)):
                elapsed = time.time() - start_time
                run_loss = total_loss / max(total, 1)
                run_acc = (correct / max(total, 1)) * 100.0
                print(
                    f"    [Epoch {epoch_num}/{total_epochs} | Batch {batch_idx}/{len(loader)}] "
                    f"Loss: {run_loss:.4f} | Acc: {run_acc:.2f}% | Elapsed: {elapsed:.1f}s",
                    flush=True
                )

    avg_loss = total_loss / max(total, 1)
    acc = (correct / max(total, 1)) * 100.0
    return avg_loss, acc


def evaluate_per_class(model, loader, device):
    model.eval()
    class_correct = Counter()
    class_total = Counter()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            for y_true, y_pred in zip(labels.tolist(), preds.tolist()):
                class_total[y_true] += 1
                if y_true == y_pred:
                    class_correct[y_true] += 1

    breakdown = {}
    for cid, cname in enumerate(CLASS_NAMES):
        tot = class_total[cid]
        cor = class_correct[cid]
        breakdown[cname] = {
            "correct": cor,
            "total": tot,
            "acc": round((cor / tot) * 100.0, 2) if tot > 0 else None,
        }
    return breakdown


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    print("=" * 70, flush=True)
    print("HELD-OUT RECORDING SONAR POLAR EVALUATION (FASTVIT-T8)", flush=True)
    print("=" * 70, flush=True)
    print(f"Held-out unseen recording : {HELD_OUT_RECORDING}", flush=True)
    print(f"Device: {device} | Image: {IMAGE_SIZE}x{IMAGE_SIZE} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE}", flush=True)

    all_items = load_all_valid_sonar_items()
    train_items, val_items, test_items = build_heldout_splits(
        all_items, HELD_OUT_RECORDING, VAL_FRACTION_OF_TRAIN_POOL, SEED
    )

    print(
        f"Split sizes -> train={len(train_items)}, val={len(val_items)}, "
        f"unseen_test({HELD_OUT_RECORDING})={len(test_items)}",
        flush=True
    )
    print("Unseen test class counts:", dict(Counter(x["class_name"] for x in test_items)), flush=True)

    train_loader = DataLoader(HeldOutSonarDataset(train_items, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(HeldOutSonarDataset(val_items, augment=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(HeldOutSonarDataset(test_items, augment=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = -1.0
    ckpt_path = CKPT_DIR / f"fastvit_sonar_heldout_{HELD_OUT_RECORDING}.pth"
    history = []

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, epoch_num=epoch, total_epochs=EPOCHS
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()
        ep_sec = time.time() - ep_start

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 2),
            "seconds": round(ep_sec, 1),
        })

        saved_mark = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)
            saved_mark = " [BEST]"

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} ({ep_sec:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%{saved_mark}",
            flush=True
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device, optimizer=None)
    per_class = evaluate_per_class(model, test_loader, device)

    report = {
        "model_name": MODEL_NAME,
        "modality": "aris_polar_png",
        "split_mode": "recording_held_out",
        "held_out_recording": HELD_OUT_RECORDING,
        "counts": {
            "train": len(train_items),
            "val": len(val_items),
            "unseen_test": len(test_items),
        },
        "best_val_acc": round(best_val_acc, 2),
        "unseen_test_loss": round(test_loss, 4),
        "unseen_test_acc": round(test_acc, 2),
        "per_class_unseen_test": per_class,
        "checkpoint": str(ckpt_path),
        "history": history,
    }

    report_path = RESULTS_DIR / f"fastvit_sonar_heldout_{HELD_OUT_RECORDING}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70, flush=True)
    print(f"Held-Out Recording : {HELD_OUT_RECORDING}", flush=True)
    print(f"Best Val Acc       : {best_val_acc:.2f}%", flush=True)
    print(f"Unseen Test Loss   : {test_loss:.4f}", flush=True)
    print(f"Unseen Test Acc    : {test_acc:.2f}%", flush=True)
    print(f"Per-Class Breakdown: {json.dumps(per_class)}", flush=True)
    print(f"Checkpoint         : {ckpt_path}", flush=True)
    print(f"Report saved       : {report_path}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()