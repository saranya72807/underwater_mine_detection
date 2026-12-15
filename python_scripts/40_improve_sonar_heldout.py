import json
import random
import time
from pathlib import Path
import cv2
import numpy as np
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

HELDOUT_RECORDING = "2023-09-21_124735"
MODEL_NAME = "fastvit_t8.apple_in1k"
IMG_SIZE = 192
NUM_CLASSES = 3
BATCH_SIZE = 16
EPOCHS = 8
LR = 1.5e-4
WEIGHT_DECAY = 1e-2
SEED = 42

CLASS_NAMES = [
    "100lbs_aircraft_bomb",
    "mortar_shell",
    "incindiary_grenade",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def norm_frame_id(raw_val) -> str:
    s = str(raw_val).strip()
    try:
        return f"{int(float(s)):04d}"
    except ValueError:
        return s


def resolve_polar_path(record: dict) -> Path:
    rec = str(record["recording"]).strip()
    fid = norm_frame_id(record["frame"])
    polar_dir = UXO_SAMPLES_DIR / rec / "aris_polar"
    p4 = polar_dir / f"{fid}.png"
    if p4.exists():
        return p4
    return polar_dir / f"{str(record['frame']).strip()}.png"


# ==================================================
# 2. ECHO-ROI CROP & ACOUSTIC AUGMENTATION
# ==================================================

def crop_sonar_active_roi(gray: np.ndarray) -> np.ndarray:
    """
    Focus on the high-intensity acoustic echo region while trimming static
    far-range / border margins that vary across recordings.
    """
    h, w = gray.shape
    # Trim outer margins where tank walls / empty range borders dominate
    y0, y1 = int(h * 0.12), int(h * 0.88)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    sub = gray[y0:y1, x0:x1]

    # Locate smoothed peak acoustic return and take a generous window around it
    blur = cv2.GaussianBlur(sub, (31, 31), 0)
    _, _, _, max_loc = cv2.minMaxLoc(blur)
    cx, cy = max_loc

    sh, sw = sub.shape
    win_h = int(sh * 0.65)
    win_w = int(sw * 0.65)

    top = max(0, min(sh - win_h, cy - win_h // 2))
    left = max(0, min(sw - win_w, cx - win_w // 2))
    return sub[top : top + win_h, left : left + win_w]


def augment_sonar_domain_invariant(gray: np.ndarray) -> np.ndarray:
    """Simulate gantry range/azimuth shifts, gain changes, and acoustic speckle."""
    h, w = gray.shape

    # 1. Horizontal azimuth flip
    if random.random() < 0.5:
        gray = np.ascontiguousarray(gray[:, ::-1])

    # 2. Random range (Y) and azimuth (X) translation + slight scale
    tx = random.uniform(-0.14, 0.14) * w
    ty = random.uniform(-0.16, 0.16) * h
    scale = random.uniform(0.88, 1.14)
    M = np.array([[scale, 0, tx], [0, scale, ty]], dtype=np.float32)
    gray = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # 3. Acoustic gain / contrast jitter + multiplicative speckle
    img = gray.astype(np.float32)
    gain = random.uniform(0.75, 1.25)
    bias = random.uniform(-18.0, 18.0)
    speckle = np.random.normal(1.0, 0.08, size=img.shape).astype(np.float32)
    img = img * gain * speckle + bias

    # 4. Random cutout patch to prevent memorizing background artifacts
    if random.random() < 0.5:
        eh = random.randint(int(h * 0.10), int(h * 0.25))
        ew = random.randint(int(w * 0.10), int(w * 0.25))
        ey = random.randint(0, max(1, h - eh))
        ex = random.randint(0, max(1, w - ew))
        img[ey : ey + eh, ex : ex + ew] = float(np.median(img))

    return np.clip(img, 0, 255).astype(np.uint8)


def preprocess_sonar(gray: np.ndarray, is_train: bool) -> torch.Tensor:
    roi = crop_sonar_active_roi(gray)
    # Local contrast normalization reduces recording-level intensity bias
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    roi = clahe.apply(roi)

    if is_train:
        roi = augment_sonar_domain_invariant(roi)

    resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


class HeldOutSonarDataset(Dataset):
    def __init__(self, records: list, is_train: bool):
        self.records = records
        self.is_train = is_train

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        polar_path, label = self.records[idx]
        gray = cv2.imread(str(polar_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Failed to read SONAR image: {polar_path}")
        return preprocess_sonar(gray, self.is_train), torch.tensor(label, dtype=torch.long)


# ==================================================
# 3. LOAD DEDUPLICATED RECORDS & RUN EXPERIMENT
# ==================================================

def collect_records_by_recording():
    seen = set()
    by_rec = {}
    for split_name in ("uxo_train.json", "uxo_val.json", "uxo_test.json"):
        p = ANN_DIR / split_name
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        for rec in data:
            rname = str(rec["recording"]).strip()
            fid = norm_frame_id(rec["frame"])
            key = (rname, fid)
            if key in seen:
                continue
            seen.add(key)

            cls_id = rec.get("class_id")
            if cls_id is None and rec.get("class_name") in CLASS_NAMES:
                cls_id = CLASS_NAMES.index(rec["class_name"])
            polar_path = resolve_polar_path(rec)
            if cls_id is not None and polar_path.exists():
                by_rec.setdefault(rname, []).append((polar_path, int(cls_id)))
    return by_rec


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += y.size(0)
    denom = max(total, 1)
    return round((correct / denom) * 100.0, 2), round(total_loss / denom, 4), correct, total


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_rec = collect_records_by_recording()

    test_records = by_rec[HELDOUT_RECORDING]
    seen_records = []
    for rname, items in by_rec.items():
        if rname != HELDOUT_RECORDING:
            seen_records.extend(items)

    rng = random.Random(SEED)
    rng.shuffle(seen_records)
    val_size = int(0.15 * len(seen_records))
    val_records = seen_records[:val_size]
    train_records = seen_records[val_size:]

    train_loader = DataLoader(HeldOutSonarDataset(train_records, is_train=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(HeldOutSonarDataset(val_records, is_train=False), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(HeldOutSonarDataset(test_records, is_train=False), batch_size=BATCH_SIZE, shuffle=False)

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES, drop_rate=0.35).to(device)

    # Freeze early stem/stage 0 to reduce overfitting to seen tank backgrounds
    for name, param in model.named_parameters():
        if name.startswith("stem.") or name.startswith("stages.0."):
            param.requires_grad = False

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_ckpt = CKPT_DIR / f"fastvit_sonar_roi_heldout_{HELDOUT_RECORDING}.pth"
    best_val_acc = -1.0

    print("=" * 74, flush=True)
    print(f"DOMAIN-INVARIANT SONAR ROI TRAINING (HELD-OUT: {HELDOUT_RECORDING})", flush=True)
    print("=" * 74, flush=True)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc, val_loss, _, _ = evaluate(model, val_loader, criterion, device)
        test_acc, test_loss, corr, tot = evaluate(model, test_loader, criterion, device)
        mark = ""
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt)
            mark = " [BEST]"

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} ({time.time() - t0:.1f}s) | "
            f"Val Acc: {val_acc:6.2f}% | Unseen Test Acc: {test_acc:6.2f}% ({corr}/{tot}){mark}",
            flush=True,
        )

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    final_acc, final_loss, corr, tot = evaluate(model, test_loader, criterion, device)

    out_json = RESULTS_DIR / f"sonar_roi_heldout_{HELDOUT_RECORDING}_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "held_out_recording": HELDOUT_RECORDING,
                "baseline_unseen_acc": 55.36,
                "improved_unseen_acc": final_acc,
                "unseen_test_loss": final_loss,
                "correct": corr,
                "total": tot,
                "checkpoint": str(best_ckpt),
            },
            f,
            indent=2,
        )

    print("=" * 74, flush=True)
    print(f"BEFORE vs. AFTER UNSEEN RECORDING ({HELDOUT_RECORDING}): 55.36% -> {final_acc:.2f}% ({corr}/{tot})", flush=True)
    print(f"Saved results: {out_json}", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()