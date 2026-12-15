import json
import time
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

MODEL_NAME = "fastvit_t8.apple_in1k"
IMAGE_SIZE = 192
NUM_CLASSES = 3
BATCH_SIZE = 16
EPOCHS = 10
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
# 2. DATASET & IMAGE LOADING
# ==================================================

def set_seed(seed: int):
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


class SonarPolarClassificationDataset(Dataset):
    def __init__(self, split_json_path: Path, augment: bool = False):
        with open(split_json_path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)

        self.samples = []
        missing = 0
        for rec in raw_records:
            cls_id = rec.get("class_id")
            if cls_id is None and "class_name" in rec and rec["class_name"] in CLASS_NAMES:
                cls_id = CLASS_NAMES.index(rec["class_name"])
            if cls_id is None:
                continue

            polar_path = resolve_polar_path(rec)
            if not polar_path.exists():
                missing += 1
                continue

            self.samples.append((polar_path, int(cls_id)))

        if missing > 0:
            print(f"Warning [{split_json_path.name}]: skipped {missing} missing aris_polar files.", flush=True)
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        polar_path, label = self.samples[idx]
        x = preprocess_sonar_polar(polar_path, IMAGE_SIZE)

        if self.augment and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])

        return x, torch.tensor(label, dtype=torch.long)


# ==================================================
# 3. TRAINING & EVALUATION HELPERS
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


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    print("=" * 65, flush=True)
    print("FASTVIT-T8 ARIS POLAR SONAR 3-CLASS TRAINING", flush=True)
    print("=" * 65, flush=True)
    print(
        f"Device: {device} | Image: {IMAGE_SIZE}x{IMAGE_SIZE} | "
        f"Epochs: {EPOCHS} | Batch size: {BATCH_SIZE}",
        flush=True
    )

    train_ds = SonarPolarClassificationDataset(ANN_DIR / "uxo_train.json", augment=True)
    val_ds = SonarPolarClassificationDataset(ANN_DIR / "uxo_val.json", augment=False)
    test_ds = SonarPolarClassificationDataset(ANN_DIR / "uxo_test.json", augment=False)

    print(
        f"Loaded SONAR polar samples -> train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}",
        flush=True
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = -1.0
    best_ckpt_path = CKPT_DIR / "fastvit_sonar_polar_cls_best.pth"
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
            torch.save(model.state_dict(), best_ckpt_path)
            saved_mark = " [BEST]"

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} ({ep_sec:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%{saved_mark}",
            flush=True
        )

    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device, optimizer=None)

    summary = {
        "model_name": MODEL_NAME,
        "modality": "aris_polar_png",
        "image_size": IMAGE_SIZE,
        "best_val_acc": round(best_val_acc, 2),
        "test_loss": round(test_loss, 4),
        "test_acc": round(test_acc, 2),
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }

    report_path = RESULTS_DIR / "fastvit_sonar_polar_cls_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 65, flush=True)
    print(f"Best Val Acc : {best_val_acc:.2f}%", flush=True)
    print(f"Test Loss    : {test_loss:.4f}", flush=True)
    print(f"Test Acc     : {test_acc:.2f}%", flush=True)
    print(f"Checkpoint   : {best_ckpt_path}", flush=True)
    print(f"Report saved : {report_path}", flush=True)
    print("=" * 65, flush=True)


if __name__ == "__main__":
    main()