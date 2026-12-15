import importlib.util
import inspect
import json
import time
from pathlib import Path
import cv2
import numpy as np
import timm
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
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RGB_CKPT_PATH = CKPT_DIR / "fastvit_uxo_rgb_working.pth"
SONAR_CKPT_PATH = CKPT_DIR / "fastvit_sonar_polar_cls_best.pth"

MODEL_NAME = "fastvit_t8.apple_in1k"
RGB_IMG_SIZE = 256
SONAR_IMG_SIZE = 192
NUM_CLASSES = 3
BATCH_SIZE = 16
FUSION_ALPHA = 0.5  # weight on RGB probabilities; (1 - FUSION_ALPHA) on SONAR

# Turbidity levels: (blur_sigma, contrast_scale, brightness_shift, haze_strength)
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
# 2. IMAGE PREPROCESSING & SIMULATED TURBIDITY
# ==================================================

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


def resolve_polar_path(record: dict) -> Path:
    rec = str(record["recording"]).strip()
    fid = norm_frame_id(record["frame"])
    polar_dir = UXO_SAMPLES_DIR / rec / "aris_polar"
    p4 = polar_dir / f"{fid}.png"
    if p4.exists():
        return p4
    return polar_dir / f"{str(record['frame']).strip()}.png"


def apply_underwater_turbidity(rgb_uint8: np.ndarray, level_name: str) -> np.ndarray:
    """Simulate underwater backscatter haze, contrast attenuation, and optical blur."""
    sigma, contrast, brightness, haze = TURBIDITY_LEVELS[level_name]
    if level_name == "clean":
        return rgb_uint8

    img = rgb_uint8.astype(np.float32)

    if sigma > 0:
        ksize = int(max(3, round(sigma * 4) | 1))
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    # Contrast attenuation around mid-gray + brightness shift
    img = (img - 127.5) * contrast + 127.5 + brightness

    # Underwater blue-green scattering veil (RGB order)
    veil = np.array([75.0, 145.0, 155.0], dtype=np.float32).reshape(1, 1, 3)
    img = (1.0 - haze) * img + haze * veil

    return np.clip(img, 0, 255).astype(np.uint8)


def to_imagenet_tensor(img_uint8: np.ndarray, size: int) -> torch.Tensor:
    resized = cv2.resize(img_uint8, (size, size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


class PairedMultimodalDataset(Dataset):
    def __init__(self, split_json_path: Path, turbidity_level: str = "clean"):
        with open(split_json_path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)

        self.turbidity_level = turbidity_level
        self.samples = []
        skipped = 0

        for rec in raw_records:
            cls_id = rec.get("class_id")
            if cls_id is None and rec.get("class_name") in CLASS_NAMES:
                cls_id = CLASS_NAMES.index(rec["class_name"])
            if cls_id is None:
                skipped += 1
                continue

            rgb_path = resolve_rgb_path(rec)
            polar_path = resolve_polar_path(rec)
            if not rgb_path.exists() or not polar_path.exists():
                skipped += 1
                continue

            self.samples.append((rgb_path, polar_path, int(cls_id)))

        if skipped > 0:
            print(f"Warning: skipped {skipped} records missing RGB or SONAR polar files.", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        rgb_path, polar_path, label = self.samples[idx]

        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_degraded = apply_underwater_turbidity(rgb, self.turbidity_level)
        rgb_tensor = to_imagenet_tensor(rgb_degraded, RGB_IMG_SIZE)

        gray = cv2.imread(str(polar_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Failed to read SONAR polar image: {polar_path}")
        polar_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        sonar_tensor = to_imagenet_tensor(polar_rgb, SONAR_IMG_SIZE)

        return rgb_tensor, sonar_tensor, torch.tensor(label, dtype=torch.long)


# ==================================================
# 3. MODEL LOADING & LOGIT EXTRACTION
# ==================================================

def instantiate_fastvit_detector(det_cls, device: torch.device) -> nn.Module:
    """Instantiate FastViTDetector adaptively based on its __init__ signature."""
    sig = inspect.signature(det_cls.__init__)
    params = sig.parameters
    kwargs = {}

    model_arg_candidates = ["model_name", "backbone_name", "timm_model_name", "arch", "backbone"]
    for name in model_arg_candidates:
        if name in params:
            kwargs[name] = MODEL_NAME
            break

    if "num_classes" in params:
        kwargs["num_classes"] = NUM_CLASSES
    if "pretrained" in params:
        kwargs["pretrained"] = False
    if "freeze_backbone" in params:
        kwargs["freeze_backbone"] = False

    return det_cls(**kwargs).to(device)


def load_rgb_detector_model(ckpt_path: Path, device: torch.device) -> nn.Module:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"RGB checkpoint not found: {ckpt_path}")

    mod_path = Path(__file__).resolve().parent / "22_fastvit_detection_model.py"
    spec = importlib.util.spec_from_file_location("fastvit_det_mod", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = instantiate_fastvit_detector(mod.FastViTDetector, device)

    raw_state = torch.load(ckpt_path, map_location=device)
    if isinstance(raw_state, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in raw_state and isinstance(raw_state[k], dict):
                raw_state = raw_state[k]
                break

    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_state.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(
        f"Loaded FastViTDetector -> missing keys: {len(missing)}, unexpected keys: {len(unexpected)}",
        flush=True,
    )
    model.eval()
    return model


def extract_detector_class_logits(detector_out: dict) -> torch.Tensor:
    """Pool spatial [B, C, H, W] class map using objectness softmax weights -> [B, C]."""
    class_map = detector_out["classes"]  # [B, num_classes, H, W]
    if "objectness" in detector_out and detector_out["objectness"] is not None:
        obj_logits = detector_out["objectness"].squeeze(1)  # [B, H, W]
        b, h, w = obj_logits.shape
        weights = F.softmax(obj_logits.view(b, -1), dim=-1).view(b, 1, h, w)
        return (class_map * weights).sum(dim=(-2, -1))
    return class_map.mean(dim=(-2, -1))


def load_sonar_classifier(ckpt_path: Path, device: torch.device) -> nn.Module:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SONAR checkpoint not found: {ckpt_path}")
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


# ==================================================
# 4. EVALUATION ACROSS TURBIDITY LEVELS
# ==================================================

def evaluate_turbidity_level(
    rgb_model: nn.Module,
    sonar_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    alpha: float,
) -> dict:
    rgb_correct = 0
    sonar_correct = 0
    fused_correct = 0
    total = 0

    with torch.no_grad():
        for rgb_x, sonar_x, labels in loader:
            rgb_x = rgb_x.to(device)
            sonar_x = sonar_x.to(device)
            labels = labels.to(device)

            rgb_logits = extract_detector_class_logits(rgb_model(rgb_x))
            sonar_logits = sonar_model(sonar_x)

            rgb_probs = F.softmax(rgb_logits, dim=-1)
            sonar_probs = F.softmax(sonar_logits, dim=-1)
            fused_probs = alpha * rgb_probs + (1.0 - alpha) * sonar_probs

            rgb_pred = rgb_probs.argmax(dim=-1)
            sonar_pred = sonar_probs.argmax(dim=-1)
            fused_pred = fused_probs.argmax(dim=-1)

            rgb_correct += (rgb_pred == labels).sum().item()
            sonar_correct += (sonar_pred == labels).sum().item()
            fused_correct += (fused_pred == labels).sum().item()
            total += labels.size(0)

    denom = max(total, 1)
    return {
        "samples": total,
        "rgb_only_acc": round((rgb_correct / denom) * 100.0, 2),
        "sonar_only_acc": round((sonar_correct / denom) * 100.0, 2),
        "fused_acc": round((fused_correct / denom) * 100.0, 2),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_json = ANN_DIR / "uxo_test.json"
    if not test_json.exists():
        raise FileNotFoundError(f"Test split JSON not found: {test_json}")

    print("=" * 74, flush=True)
    print("RGB + SONAR LATE FUSION UNDER SIMULATED UNDERWATER TURBIDITY", flush=True)
    print("=" * 74, flush=True)
    print(f"Device: {device} | Fusion Alpha (RGB weight): {FUSION_ALPHA:.2f}", flush=True)

    rgb_model = load_rgb_detector_model(RGB_CKPT_PATH, device)
    sonar_model = load_sonar_classifier(SONAR_CKPT_PATH, device)

    results = {}
    for level in TURBIDITY_LEVELS:
        t0 = time.time()
        ds = PairedMultimodalDataset(test_json, turbidity_level=level)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        metrics = evaluate_turbidity_level(rgb_model, sonar_model, loader, device, FUSION_ALPHA)
        metrics["eval_seconds"] = round(time.time() - t0, 1)
        results[level] = metrics

        print(
            f"[{level:<18}] RGB-Only: {metrics['rgb_only_acc']:6.2f}% | "
            f"SONAR-Only: {metrics['sonar_only_acc']:6.2f}% | "
            f"Fused: {metrics['fused_acc']:6.2f}% ({metrics['eval_seconds']}s)",
            flush=True,
        )

    out_path = RESULTS_DIR / "rgb_sonar_fusion_turbidity_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fusion_alpha": FUSION_ALPHA,
                "rgb_checkpoint": str(RGB_CKPT_PATH),
                "sonar_checkpoint": str(SONAR_CKPT_PATH),
                "results_by_turbidity": results,
            },
            f,
            indent=2,
        )

    print("=" * 74, flush=True)
    print(f"Saved fusion benchmark to: {out_path}", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()