import importlib.util
import inspect
import json
import os
import random
import time
from pathlib import Path
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
ANN_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HELDOUT = "2023-09-21_124735"
MODEL_NAME = "fastvit_t8.apple_in1k"
NUM_CLASSES = 3
CLASS_NAMES = ["100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"]

# Set True to retrain SONAR with class-balanced loss + Mixup + val_loss checkpointing
RUN_BALANCED_RETRAIN = False
EPOCHS = 6
BATCH_SIZE = 32
LR = 1.5e-4
SEED = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def norm_fid(v) -> str:
    s = str(v).strip()
    try:
        return f"{int(float(s)):04d}"
    except ValueError:
        return s


# ==================================================
# 2. DATA COLLECTION
# ==================================================

def collect_all_recordings():
    seen = set()
    by_rec = {}
    for fn in ("uxo_train.json", "uxo_val.json", "uxo_test.json"):
        p = ANN_DIR / fn
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            records = json.load(f)
        for r in records:
            rec = str(r.get("recording", "")).strip()
            fid = norm_fid(r.get("frame", ""))
            if (rec, fid) in seen:
                continue
            seen.add((rec, fid))

            cid = r.get("class_id")
            if cid is None and r.get("class_name") in CLASS_NAMES:
                cid = CLASS_NAMES.index(r["class_name"])

            rp = (
                PROJECT_ROOT / r["image_path"]
                if r.get("image_path")
                else UXO_SAMPLES_DIR / rec / "gopro" / f"{fid}.jpg"
            )
            pp = UXO_SAMPLES_DIR / rec / "aris_polar" / f"{fid}.png"
            if not pp.exists():
                pp = UXO_SAMPLES_DIR / rec / "aris_polar" / f"{str(r.get('frame', '')).strip()}.png"

            if cid is not None and rp.exists() and pp.exists():
                by_rec.setdefault(rec, []).append((rp, pp, int(cid)))
    return by_rec


# ==================================================
# 3. MULTI-VIEW SONAR ROI EXTRACTION (REDUCES CROP JITTER)
# ==================================================

def extract_sonar_multiview_rois(polar_path: Path) -> np.ndarray:
    """
    Returns [6, 192, 192] uint8 array:
    5 shifted echo-centered crops (center + 4 offsets) + 1 horizontal flip.
    Eliminates single-peak minMaxLoc sensitivity to tank wall reflections.
    """
    gray = cv2.imread(str(polar_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Missing SONAR image: {polar_path}")

    # Match full-aspect resolution closer to original 40_improve_sonar_heldout.py
    work_w, work_h = 756, 409
    small = cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA)

    y0, y1 = int(work_h * 0.12), int(work_h * 0.88)
    x0, x1 = int(work_w * 0.15), int(work_w * 0.85)
    sub = small[y0:y1, x0:x1]

    blur = cv2.GaussianBlur(sub, (21, 21), 0)
    _, _, _, loc = cv2.minMaxLoc(blur)
    cx, cy = loc

    sh, sw = sub.shape
    wh = max(48, int(sh * 0.65))
    ww = max(48, int(sw * 0.65))

    dx = int(sw * 0.08)
    dy = int(sh * 0.08)
    centers = [
        (cx, cy),
        (cx - dx, cy - dy),
        (cx + dx, cy - dy),
        (cx - dx, cy + dy),
        (cx + dx, cy + dy),
    ]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    views = []
    for ox, oy in centers:
        top = max(0, min(sh - wh, oy - wh // 2))
        left = max(0, min(sw - ww, ox - ww // 2))
        roi = clahe.apply(sub[top : top + wh, left : left + ww])
        r192 = cv2.resize(roi, (192, 192), interpolation=cv2.INTER_AREA)
        views.append(r192)

    # Add horizontal azimuth flip of primary center crop
    views.append(np.ascontiguousarray(views[0][:, ::-1]))
    return np.stack(views, axis=0)


def uint8_to_norm_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32).unsqueeze(1) / 255.0
    t = t.repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (t - mean) / std


def prep_rgb(p: Path) -> torch.Tensor:
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t - mean) / std


# ==================================================
# 4. OPTIONAL CLASS-BALANCED MIXUP RETRAINING
# ==================================================

def retrain_balanced_sonar(seen_samples: list, test_samples: list, device: torch.device) -> Path:
    print("\n--- Retraining SONAR with Class-Balanced Loss + Mixup + Val-Loss Checkpointing ---", flush=True)
    rng = random.Random(SEED)
    items = list(seen_samples)
    rng.shuffle(items)
    val_n = int(0.15 * len(items))
    val_items = items[:val_n]
    train_items = items[val_n:]

    # Use center crop [0] for fast RAM training
    train_x = np.stack([extract_sonar_multiview_rois(x[1])[0] for x in train_items], axis=0)
    train_y = np.array([x[2] for x in train_items], dtype=np.int64)
    val_x = np.stack([extract_sonar_multiview_rois(x[1])[0] for x in val_items], axis=0)
    val_y = np.array([x[2] for x in val_items], dtype=np.int64)

    # Inverse class-frequency weights so mortar_shell doesn't dominate
    class_counts = np.bincount(train_y, minlength=NUM_CLASSES).astype(np.float32)
    class_weights = class_counts.sum() / (NUM_CLASSES * np.maximum(class_counts, 1.0))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    print(f"Train class counts: {class_counts.astype(int).tolist()} | Loss weights: {np.round(class_weights, 2).tolist()}", flush=True)

    model = timm.create_model(
        MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES, drop_rate=0.40, drop_path_rate=0.15
    ).to(device)
    for name, param in model.named_parameters():
        if name.startswith("stem.") or name.startswith("stages.0.") or name.startswith("stages.1."):
            param.requires_grad = False

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_ckpt = CKPT_DIR / f"fastvit_sonar_balanced_heldout_{HELDOUT}.pth"
    best_val_loss = float("inf")
    loader = DataLoader(TensorDataset(torch.arange(len(train_y))), batch_size=BATCH_SIZE, shuffle=True)

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        for (idx_b,) in loader:
            idx_np = idx_b.numpy()
            imgs = train_x[idx_np].copy()
            # Fast batch augmentation: random flip + shift + gain/noise
            for i in range(len(imgs)):
                im = imgs[i]
                if random.random() < 0.5:
                    im = np.ascontiguousarray(im[:, ::-1])
                tx = random.uniform(-0.14, 0.14) * 192
                ty = random.uniform(-0.14, 0.14) * 192
                sc = random.uniform(0.88, 1.12)
                M = np.array([[sc, 0.0, tx], [0.0, sc, ty]], dtype=np.float32)
                im = cv2.warpAffine(im, M, (192, 192), borderMode=cv2.BORDER_REFLECT_101)
                f = im.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-15, 15)
                imgs[i] = np.clip(f + np.random.normal(0, 7.0, (192, 192)), 0, 255).astype(np.uint8)

            xb = uint8_to_norm_tensor(imgs, device)
            yb = torch.from_numpy(train_y[idx_np]).to(device=device, dtype=torch.long)

            # Mixup regularization (alpha=0.2) to smooth cross-session boundaries
            if random.random() < 0.5 and xb.size(0) > 1:
                lam = float(np.random.beta(0.2, 0.2))
                perm = torch.randperm(xb.size(0), device=device)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                loss = lam * criterion(model(xb), yb) + (1.0 - lam) * criterion(model(xb), yb[perm])
            else:
                loss = criterion(model(xb), yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation by lowest loss (avoids 100.00% val_acc tie bug)
        model.eval()
        v_loss, v_corr = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(val_y), BATCH_SIZE):
                e = min(s + BATCH_SIZE, len(val_y))
                vx = uint8_to_norm_tensor(val_x[s:e], device)
                vy = torch.from_numpy(val_y[s:e]).to(device=device, dtype=torch.long)
                vout = model(vx)
                v_loss += criterion(vout, vy).item() * (e - s)
                v_corr += (vout.argmax(-1) == vy).sum().item()
        v_loss /= max(len(val_y), 1)
        v_acc = (v_corr / max(len(val_y), 1)) * 100.0

        mark = ""
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(model.state_dict(), best_ckpt)
            mark = " [BEST VAL LOSS]"

        print(f"Epoch {ep:02d}/{EPOCHS:02d} ({time.time()-t0:.1f}s) | Val Loss: {v_loss:.4f} | Val Acc: {v_acc:.2f}%{mark}", flush=True)

    return best_ckpt


# ==================================================
# 5. LOAD MODELS & RUN MULTI-VIEW + TEMPERATURE FUSION
# ==================================================

def load_rgb(dev: torch.device):
    ckpt = CKPT_DIR / "fastvit_uxo_rgb_turbidity_robust.pth"
    if not ckpt.exists():
        ckpt = CKPT_DIR / "fastvit_uxo_rgb_working.pth"
    spec = importlib.util.spec_from_file_location("m22", Path(__file__).resolve().parent / "22_fastvit_detection_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sig = inspect.signature(mod.FastViTDetector.__init__).parameters
    kw = {}
    for k in ("model_name", "backbone_name", "timm_model_name", "arch", "backbone"):
        if k in sig:
            kw[k] = MODEL_NAME
            break
    if "num_classes" in sig:
        kw["num_classes"] = NUM_CLASSES
    if "pretrained" in sig:
        kw["pretrained"] = False
    if "freeze_backbone" in sig:
        kw["freeze_backbone"] = False
    m = mod.FastViTDetector(**kw).to(dev)
    sd = torch.load(ckpt, map_location=dev)
    if isinstance(sd, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    m.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    m.eval()
    return m, ckpt.name


def load_sonar(ckpt_path: Path, dev: torch.device):
    m = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES).to(dev)
    sd = torch.load(ckpt_path, map_location=dev)
    if isinstance(sd, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    m.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    m.eval()
    return m


def counts(arr: np.ndarray) -> dict:
    return {CLASS_NAMES[i]: int((arr == i).sum()) for i in range(NUM_CLASSES)}


def main():
    t0 = time.time()
    set_seed(SEED)
    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    by_rec = collect_all_recordings()
    test_samples = by_rec[HELDOUT]
    seen_samples = [item for r, items in by_rec.items() if r != HELDOUT for item in items]

    if RUN_BALANCED_RETRAIN:
        sonar_ckpt = retrain_balanced_sonar(seen_samples, test_samples, dev)
    else:
        bal_ckpt = CKPT_DIR / f"fastvit_sonar_balanced_heldout_{HELDOUT}.pth"
        sonar_ckpt = bal_ckpt if bal_ckpt.exists() else (CKPT_DIR / f"fastvit_sonar_roi_heldout_{HELDOUT}.pth")

    rgb_model, rgb_name = load_rgb(dev)
    sonar_model = load_sonar(sonar_ckpt, dev)

    y = np.array([s[2] for s in test_samples], dtype=np.int64)
    rgb_probs = []
    sonar_logits_mv = []

    with torch.no_grad():
        for i in range(0, len(test_samples), BATCH_SIZE):
            batch = test_samples[i : i + BATCH_SIZE]
            rx = torch.stack([prep_rgb(x[0]) for x in batch]).to(dev)
            out = rgb_model(rx)
            cmap = out["classes"]
            if out.get("objectness") is not None:
                obj = out["objectness"].squeeze(1)
                w = F.softmax(obj.view(obj.size(0), -1), dim=-1).view(obj.size(0), 1, obj.size(1), obj.size(2))
                rlog = (cmap * w).sum(dim=(-2, -1))
            else:
                rlog = cmap.mean(dim=(-2, -1))
            rgb_probs.append(F.softmax(rlog, dim=-1).cpu().numpy())

            # 6-view multi-crop SONAR logits averaged per frame
            mv_batch = np.stack([extract_sonar_multiview_rois(x[1]) for x in batch], axis=0)  # [B, 6, 192, 192]
            b_sz, n_views, h, w = mv_batch.shape
            sx = uint8_to_norm_tensor(mv_batch.reshape(b_sz * n_views, h, w), dev)
            s_logits = sonar_model(sx).view(b_sz, n_views, NUM_CLASSES).mean(dim=1)
            sonar_logits_mv.append(s_logits.cpu())

    pr = np.concatenate(rgb_probs, axis=0)
    s_logits_all = torch.cat(sonar_logits_mv, dim=0)
    ps_raw = F.softmax(s_logits_all, dim=-1).numpy()

    # Temperature scaling (T=2.5) softens overconfident false-positive SONAR logits
    ps_cal = F.softmax(s_logits_all / 2.5, dim=-1).numpy()

    print("=" * 76, flush=True)
    print(f"MULTI-VIEW SONAR & TEMPERATURE-CALIBRATED FUSION ({HELDOUT}, n={len(y)})", flush=True)
    print(f"SONAR checkpoint : {sonar_ckpt.name}", flush=True)
    print(f"6-View SONAR-Only: {(ps_raw.argmax(-1)==y).mean()*100:.2f}% | {counts(ps_raw.argmax(-1))}", flush=True)
    print("-" * 76, flush=True)
    for a in [0.50, 0.65, 0.80, 1.00]:
        acc_uncal = ((a * ps_raw + (1.0 - a) * pr).argmax(-1) == y).mean() * 100.0
        acc_cal = ((a * ps_cal + (1.0 - a) * pr).argmax(-1) == y).mean() * 100.0
        print(
            f"alpha={a:4.2f} | Uncalibrated Fusion: {acc_uncal:6.2f}%  -->  "
            f"Temp-Calibrated Fusion (T=2.5): {acc_cal:6.2f}%",
            flush=True,
        )
    print("=" * 76, flush=True)
    print(f"Completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()