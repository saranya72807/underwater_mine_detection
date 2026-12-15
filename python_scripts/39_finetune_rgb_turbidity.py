import importlib.util
import inspect
import json
import random
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UXO_SAMPLES_DIR = PROJECT_ROOT / "original_datasets" / "UXO" / "uxo_samples"
ANN_DIR = PROJECT_ROOT / "processed_datasets" / "annotations"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

BASE_RGB_CKPT = CKPT_DIR / "fastvit_uxo_rgb_working.pth"
ROBUST_RGB_CKPT = CKPT_DIR / "fastvit_uxo_rgb_turbidity_robust.pth"

MODEL_NAME = "fastvit_t8.apple_in1k"
RGB_IMG_SIZE = 256
NUM_CLASSES = 3
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 42

TURBIDITY_LEVELS = {
    "clean": (0.0, 1.0, 0.0, 0.0),
    "light_turbidity": (2.0, 0.80, -8.0, 0.15),
    "moderate_turbidity": (5.0, 0.60, -15.0, 0.35),
    "heavy_turbidity": (9.0, 0.40, -25.0, 0.55),
}

CLASS_NAMES = [
    "100lbs_aircraft_bomb",
    "mortar_shell",
    "incindiary_grenade",
]


# ==================================================
# 2. TURBIDITY AUGMENTATION & PREPROCESSING
# ==================================================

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


def resolve_rgb_path(record: dict) -> Path:
    img_path_str = record.get("image_path")
    if img_path_str:
        p = PROJECT_ROOT / img_path_str
        if p.exists():
            return p
        p_direct = Path(img_path_str)
        if p_direct.exists():
            return p_direct
    rec = str(record["recording"]).strip()
    fid = norm_frame_id(record["frame"])
    return UXO_SAMPLES_DIR / rec / "gopro" / f"{fid}.jpg"


def apply_turbidity_params(
    rgb_uint8: np.ndarray,
    sigma: float,
    contrast: float,
    brightness: float,
    haze: float,
) -> np.ndarray:
    if sigma <= 0 and contrast == 1.0 and brightness == 0.0 and haze <= 0:
        return rgb_uint8

    img = rgb_uint8.astype(np.float32)
    if sigma > 0:
        ksize = int(max(3, round(sigma * 4) | 1))
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    img = (img - 127.5) * contrast + 127.5 + brightness
    veil = np.array([75.0, 145.0, 155.0], dtype=np.float32).reshape(1, 1, 3)
    img = (1.0 - haze) * img + haze * veil
    return np.clip(img, 0, 255).astype(np.uint8)


def apply_underwater_turbidity(rgb_uint8: np.ndarray, level_name: str) -> np.ndarray:
    sigma, contrast, brightness, haze = TURBIDITY_LEVELS[level_name]
    return apply_turbidity_params(rgb_uint8, sigma, contrast, brightness, haze)


def apply_random_turbidity(rgb_uint8: np.ndarray) -> np.ndarray:
    """Sample across clean and light-to-heavy underwater turbidity during training."""
    if random.random() < 0.25:
        return rgb_uint8
    sigma = random.uniform(1.0, 9.5)
    contrast = random.uniform(0.38, 0.90)
    brightness = random.uniform(-26.0, 0.0)
    haze = random.uniform(0.10, 0.58)
    return apply_turbidity_params(rgb_uint8, sigma, contrast, brightness, haze)


def to_imagenet_tensor(img_uint8: np.ndarray, size: int) -> torch.Tensor:
    resized = cv2.resize(img_uint8, (size, size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


class RgbTurbidityDataset(Dataset):
    def __init__(self, split_json: Path, mode: str = "train", fixed_level: str = "clean"):
        with open(split_json, "r", encoding="utf-8") as f:
            raw_records = json.load(f)

        self.mode = mode
        self.fixed_level = fixed_level
        self.samples = []

        for rec in raw_records:
            cls_id = rec.get("class_id")
            if cls_id is None and rec.get("class_name") in CLASS_NAMES:
                cls_id = CLASS_NAMES.index(rec["class_name"])
            if cls_id is None:
                continue

            rgb_path = resolve_rgb_path(rec)
            if rgb_path.exists():
                self.samples.append((rgb_path, int(cls_id)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        rgb_path, label = self.samples[idx]
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read RGB image: {rgb_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.mode == "train":
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            rgb = apply_random_turbidity(rgb)
        else:
            rgb = apply_underwater_turbidity(rgb, self.fixed_level)

        return to_imagenet_tensor(rgb, RGB_IMG_SIZE), torch.tensor(label, dtype=torch.long)


# ==================================================
# 3. MODEL & LOGIT POOLING
# ==================================================

def load_fastvit_detector(ckpt_path: Path, device: torch.device) -> nn.Module:
    mod_path = Path(__file__).resolve().parent / "22_fastvit_detection_model.py"
    spec = importlib.util.spec_from_file_location("fastvit_det_mod", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sig = inspect.signature(mod.FastViTDetector.__init__)
    params = sig.parameters
    kwargs = {}
    for name in ("model_name", "backbone_name", "timm_model_name", "arch", "backbone"):
        if name in params:
            kwargs[name] = MODEL_NAME
            break
    if "num_classes" in params:
        kwargs["num_classes"] = NUM_CLASSES
    if "pretrained" in params:
        kwargs["pretrained"] = False
    if "freeze_backbone" in params:
        kwargs["freeze_backbone"] = False

    model = mod.FastViTDetector(**kwargs).to(device)
    raw_state = torch.load(ckpt_path, map_location=device)
    if isinstance(raw_state, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in raw_state and isinstance(raw_state[k], dict):
                raw_state = raw_state[k]
                break

    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_state.items()}
    model.load_state_dict(cleaned, strict=False)
    return model


def extract_detector_class_logits(detector_out: dict) -> torch.Tensor:
    class_map = detector_out["classes"]
    if "objectness" in detector_out and detector_out["objectness"] is not None:
        obj_logits = detector_out["objectness"].squeeze(1)
        b, h, w = obj_logits.shape
        weights = F.softmax(obj_logits.view(b, -1), dim=-1).view(b, 1, h, w)
        return (class_map * weights).sum(dim=(-2, -1))
    return class_map.mean(dim=(-2, -1))


# ==================================================
# 4. FINE-TUNE & BENCHMARK
# ==================================================

def evaluate_level(model: nn.Module, split_json: Path, level: str, device: torch.device) -> float:
    model.eval()
    loader = DataLoader(
        RgbTurbidityDataset(split_json, mode="eval", fixed_level=level),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = extract_detector_class_logits(model(images))
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return round((correct / max(total, 1)) * 100.0, 2)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_json = ANN_DIR / "uxo_train.json"
    val_json = ANN_DIR / "uxo_val.json"
    test_json = ANN_DIR / "uxo_test.json"

    print("=" * 72, flush=True)
    print("FINE-TUNING RGB FASTVIT FOR UNDERWATER TURBIDITY ROBUSTNESS", flush=True)
    print("=" * 72, flush=True)

    model = load_fastvit_detector(BASE_RGB_CKPT, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    train_loader = DataLoader(
        RgbTurbidityDataset(train_json, mode="train"),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    best_heavy_val = -1.0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = extract_detector_class_logits(model(images))
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)

            if batch_idx % 25 == 0 or batch_idx == len(train_loader):
                print(
                    f"  [Epoch {epoch}/{EPOCHS} | Batch {batch_idx}/{len(train_loader)}] "
                    f"Loss: {running_loss / total:.4f} | Acc: {(correct / total) * 100:.2f}%",
                    flush=True,
                )

        scheduler.step()
        val_heavy = evaluate_level(model, val_json, "heavy_turbidity", device)
        val_clean = evaluate_level(model, val_json, "clean", device)
        mark = ""
        if val_heavy >= best_heavy_val:
            best_heavy_val = val_heavy
            torch.save(model.state_dict(), ROBUST_RGB_CKPT)
            mark = " [BEST]"

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} ({time.time() - t0:.1f}s) | "
            f"Val Clean: {val_clean:.2f}% | Val Heavy Turbidity: {val_heavy:.2f}%{mark}",
            flush=True,
        )

    best_model = load_fastvit_detector(ROBUST_RGB_CKPT, device)
    test_results = {
        level: evaluate_level(best_model, test_json, level, device)
        for level in TURBIDITY_LEVELS
    }

    out_json = RESULTS_DIR / "rgb_turbidity_finetuned_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_checkpoint": str(BASE_RGB_CKPT),
                "robust_checkpoint": str(ROBUST_RGB_CKPT),
                "test_accuracy_by_turbidity": test_results,
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 72, flush=True)
    print("BEFORE vs. AFTER TURBIDITY FINE-TUNING (TEST SPLIT)", flush=True)
    print(f"  clean              : 98.19% -> {test_results['clean']:.2f}%", flush=True)
    print(f"  light_turbidity    : 98.70% -> {test_results['light_turbidity']:.2f}%", flush=True)
    print(f"  moderate_turbidity : 98.45% -> {test_results['moderate_turbidity']:.2f}%", flush=True)
    print(f"  heavy_turbidity    : 49.22% -> {test_results['heavy_turbidity']:.2f}%", flush=True)
    print(f"Saved robust checkpoint: {ROBUST_RGB_CKPT}", flush=True)
    print(f"Saved results JSON     : {out_json}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()