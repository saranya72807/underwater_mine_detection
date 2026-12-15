import json, os, random, time
from pathlib import Path
import cv2, numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
ANN_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

HELDOUT = "2023-09-21_124735"
MODEL_NAME = "fastvit_t8.apple_in1k"
NUM_CLASSES = 3
CLASS_NAMES = ["100lbs_aircraft_bomb", "mortar_shell", "incindiary_grenade"]
EPOCHS, BATCH_SIZE, LR, SEED = 5, 32, 8e-5, 42


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def norm_fid(v) -> str:
    s = str(v).strip()
    try:
        return f"{int(float(s)):04d}"
    except ValueError:
        return s


def collect_rgb_by_recording():
    seen, by_rec = set(), {}
    for fn in ("uxo_train.json", "uxo_val.json", "uxo_test.json"):
        p = ANN_DIR / fn
        if not p.exists():
            continue
        for r in json.load(open(p, encoding="utf-8")):
            rec = str(r.get("recording", "")).strip()
            fid = norm_fid(r.get("frame", ""))
            if (rec, fid) in seen:
                continue
            seen.add((rec, fid))
            cid = r.get("class_id")
            if cid is None and r.get("class_name") in CLASS_NAMES:
                cid = CLASS_NAMES.index(r["class_name"])
            rp = PROJECT_ROOT / r["image_path"] if r.get("image_path") else UXO_SAMPLES_DIR / rec / "gopro" / f"{fid}.jpg"
            if cid is not None and rp.exists():
                by_rec.setdefault(rec, []).append((rp, int(cid)))
    return by_rec


def load_rgb_crop(p: Path) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    cropped = rgb[int(h * 0.12):int(h * 0.88), int(w * 0.12):int(w * 0.88)]
    return cv2.resize(cropped, (192, 192), interpolation=cv2.INTER_AREA)


def apply_turbidity_and_cutout(imgs: np.ndarray, is_train: bool = True) -> np.ndarray:
    out = imgs.copy()
    for i in range(len(out)):
        im = out[i].astype(np.float32)
        if is_train:
            if random.random() < 0.5:
                im = np.ascontiguousarray(im[:, ::-1])
            ang = random.uniform(-25, 25)
            sc = random.uniform(0.75, 1.25)
            tx, ty = random.uniform(-0.18, 0.18) * 192, random.uniform(-0.18, 0.18) * 192
            M = cv2.getRotationMatrix2D((96, 96), ang, sc)
            M[:, 2] += [tx, ty]
            im = cv2.warpAffine(im, M, (192, 192), borderMode=cv2.BORDER_REFLECT_101)

        # Underwater turbidity scatter + blur so tank background/edges cannot be memorized
        veil_val = random.uniform(115, 165) if is_train else 142.0
        alpha = random.uniform(0.35, 0.65) if is_train else 0.52
        k = random.choice([5, 7, 9]) if is_train else 7
        im = cv2.GaussianBlur(im, (k, k), 0)
        veil = np.full_like(im, veil_val)
        veil[:, :, 0] *= 0.72  # realistic blue-green underwater attenuation
        im = (1.0 - alpha) * im + alpha * veil
        im += np.random.normal(0, 10.0 if is_train else 7.0, im.shape)

        # Random Cutout patch (forces part-based recognition instead of full silhouette memorization)
        if is_train and random.random() < 0.75:
            ch, cw = random.randint(48, 84), random.randint(48, 84)
            y0, x0 = random.randint(0, 192 - ch), random.randint(0, 192 - cw)
            im[y0:y0 + ch, x0:x0 + cw] = veil_val

        out[i] = np.clip(im, 0, 255).astype(np.uint8)
    return out


def to_tensor(imgs: np.ndarray, dev: torch.device) -> torch.Tensor:
    t = torch.from_numpy(imgs).to(device=dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    return (t - mean) / std


def main():
    t0 = time.time()
    set_seed(SEED)
    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    by_rec = collect_rgb_by_recording()
    test_items = by_rec[HELDOUT]
    seen_items = [x for r, items in by_rec.items() if r != HELDOUT for x in items]
    random.Random(SEED).shuffle(seen_items)

    val_n = int(0.15 * len(seen_items))
    val_items, train_items = seen_items[:val_n], seen_items[val_n:]

    tr_x = np.stack([load_rgb_crop(x[0]) for x in train_items])
    va_x = np.stack([load_rgb_crop(x[0]) for x in val_items])
    te_x = np.stack([load_rgb_crop(x[0]) for x in test_items])
    tr_y = np.array([x[1] for x in train_items], dtype=np.int64)
    va_y = np.array([x[1] for x in val_items], dtype=np.int64)
    te_y = np.array([x[1] for x in test_items], dtype=np.int64)

    counts = np.bincount(tr_y, minlength=NUM_CLASSES).astype(np.float32)
    weights = torch.tensor(counts.sum() / (NUM_CLASSES * np.maximum(counts, 1.0)), dtype=torch.float32, device=dev)

    # Low-density fine-tuning: freeze stem + stages.0 + stages.1 + stages.2
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES, drop_rate=0.60, drop_path_rate=0.25).to(dev)
    for name, p in model.named_parameters():
        if name.startswith(("stem.", "stages.0.", "stages.1.", "stages.2.")):
            p.requires_grad = False

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.15)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_ckpt = CKPT_DIR / f"fastvit_rgb_generalized_{HELDOUT}.pth"
    best_val_loss = float("inf")
    loader = DataLoader(TensorDataset(torch.arange(len(tr_y))), batch_size=BATCH_SIZE, shuffle=True)

    for ep in range(1, EPOCHS + 1):
        ep_t = time.time()
        model.train()
        for (idx_b,) in loader:
            idx = idx_b.numpy()
            xb = to_tensor(apply_turbidity_and_cutout(tr_x[idx], is_train=True), dev)
            yb = torch.from_numpy(tr_y[idx]).to(device=dev, dtype=torch.long)

            if random.random() < 0.7 and xb.size(0) > 1:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(xb.size(0), device=dev)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                loss = lam * criterion(model(xb), yb) + (1.0 - lam) * criterion(model(xb), yb[perm])
            else:
                loss = criterion(model(xb), yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss, v_corr = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va_y), BATCH_SIZE):
                e = min(s + BATCH_SIZE, len(va_y))
                vout = model(to_tensor(apply_turbidity_and_cutout(va_x[s:e], is_train=False), dev))
                vy = torch.from_numpy(va_y[s:e]).to(device=dev, dtype=torch.long)
                v_loss += criterion(vout, vy).item() * (e - s)
                v_corr += (vout.argmax(-1) == vy).sum().item()
        v_loss /= max(len(va_y), 1)
        v_acc = (v_corr / max(len(va_y), 1)) * 100.0

        mark = ""
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(model.state_dict(), best_ckpt)
            mark = " [SAVED]"
        print(f"Epoch {ep:02d}/{EPOCHS:02d} ({time.time()-ep_t:.1f}s) | Val Loss: {v_loss:.4f} | Val Acc: {v_acc:.2f}%{mark}", flush=True)

    model.load_state_dict(torch.load(best_ckpt, map_location=dev))
    model.eval()

    # Evaluate on unseen recording under realistic underwater turbidity conditions
    te_eval = apply_turbidity_and_cutout(te_x, is_train=False)
    preds = []
    with torch.no_grad():
        for s in range(0, len(te_y), BATCH_SIZE):
            e = min(s + BATCH_SIZE, len(te_y))
            p1 = F.softmax(model(to_tensor(te_eval[s:e], dev)), dim=-1)
            p2 = F.softmax(model(to_tensor(np.ascontiguousarray(te_eval[s:e, :, ::-1, :]), dev)), dim=-1)
            preds.append((0.5 * (p1 + p2)).argmax(-1).cpu().numpy())

    pred_all = np.concatenate(preds)
    unseen_acc = (pred_all == te_y).mean() * 100.0
    print(f"\nGeneralized Unseen RGB Accuracy ({HELDOUT}): {unseen_acc:.2f}% ({(pred_all==te_y).sum()}/{len(te_y)})", flush=True)
    print(f"Saved: {best_ckpt.name} | Total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
