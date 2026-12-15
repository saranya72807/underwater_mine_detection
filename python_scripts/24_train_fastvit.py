import json
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 256
NUM_CLASSES = 3

EPOCHS = 30
BATCH_SIZE_OVERRIDE = None  # Set to an int (e.g., 8) to override dataloader batch size if needed
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
UNFREEZE_BACKBONE = False

OBJECTNESS_WEIGHT = 1.0
CLASSIFICATION_WEIGHT = 1.0
BBOX_WEIGHT = 5.0
POSITIVE_WEIGHT = 8.0

CHECKPOINT_DIR = PROJECT_ROOT / "results" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "fastvit_uxo_best.pth"
HISTORY_PATH = PROJECT_ROOT / "results" / "fastvit_training_history.json"

print("Training device:", DEVICE)


# ==================================================
# 2. LOAD MODULES
# ==================================================

def load_python_file(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset_module = load_python_file(
    "uxo_dataset_loader",
    SCRIPT_DIR / "21_uxo_dataset_loader.py"
)

model_module = load_python_file(
    "fastvit_detection_model",
    SCRIPT_DIR / "22_fastvit_detection_model.py"
)

train_loader = dataset_module.train_loader
val_loader = dataset_module.val_loader
FastViTDetector = model_module.FastViTDetector


# ==================================================
# 3. BOX ENCODING / DECODING & IOU HELPERS
# ==================================================

def box_xyxy_to_normalized_cxcywh(box_xyxy, image_size=IMAGE_SIZE):
    x1, y1, x2, y2 = box_xyxy
    x1 = torch.clamp(x1, 0.0, float(image_size))
    y1 = torch.clamp(y1, 0.0, float(image_size))
    x2 = torch.clamp(x2, x1, float(image_size))
    y2 = torch.clamp(y2, y1, float(image_size))

    cx = ((x1 + x2) / 2.0) / float(image_size)
    cy = ((y1 + y2) / 2.0) / float(image_size)
    w = (x2 - x1) / float(image_size)
    h = (y2 - y1) / float(image_size)
    return cx, cy, w, h


def decode_cell_box_xyxy(cell_box_pred, grid_x, grid_y, grid_w, grid_h):
    # cell_box_pred: [offset_x, offset_y, width, height] in [0, 1]
    ox = torch.clamp(cell_box_pred[0], 0.0, 1.0)
    oy = torch.clamp(cell_box_pred[1], 0.0, 1.0)
    w = torch.clamp(cell_box_pred[2], 0.0, 1.0)
    h = torch.clamp(cell_box_pred[3], 0.0, 1.0)

    cx = torch.clamp((float(grid_x) + ox) / float(grid_w), 0.0, 1.0)
    cy = torch.clamp((float(grid_y) + oy) / float(grid_h), 0.0, 1.0)

    x1 = torch.clamp(cx - w / 2.0, 0.0, 1.0)
    y1 = torch.clamp(cy - h / 2.0, 0.0, 1.0)
    x2 = torch.clamp(cx + w / 2.0, 0.0, 1.0)
    y2 = torch.clamp(cy + h / 2.0, 0.0, 1.0)
    return torch.stack([x1, y1, x2, y2])


def compute_iou_single(pred_xyxy, gt_xyxy):
    x1 = torch.maximum(pred_xyxy[0], gt_xyxy[0])
    y1 = torch.maximum(pred_xyxy[1], gt_xyxy[1])
    x2 = torch.minimum(pred_xyxy[2], gt_xyxy[2])
    y2 = torch.minimum(pred_xyxy[3], gt_xyxy[3])

    inter_w = torch.clamp(x2 - x1, min=0.0)
    inter_h = torch.clamp(y2 - y1, min=0.0)
    inter_area = inter_w * inter_h

    area_p = torch.clamp(pred_xyxy[2] - pred_xyxy[0], min=0.0) * torch.clamp(
        pred_xyxy[3] - pred_xyxy[1], min=0.0
    )
    area_g = torch.clamp(gt_xyxy[2] - gt_xyxy[0], min=0.0) * torch.clamp(
        gt_xyxy[3] - gt_xyxy[1], min=0.0
    )

    union_area = area_p + area_g - inter_area
    if union_area.item() <= 1e-8:
        return 0.0
    return float((inter_area / union_area).item())


# ==================================================
# 4. DETECTION LOSS
# ==================================================

class FastViTDetectionLoss(nn.Module):

    def __init__(
        self,
        objectness_weight=OBJECTNESS_WEIGHT,
        classification_weight=CLASSIFICATION_WEIGHT,
        bbox_weight=BBOX_WEIGHT,
        positive_weight=POSITIVE_WEIGHT,
        image_size=IMAGE_SIZE
    ):
        super().__init__()
        self.objectness_weight = objectness_weight
        self.classification_weight = classification_weight
        self.bbox_weight = bbox_weight
        self.positive_weight = positive_weight
        self.image_size = image_size

    def forward(self, predictions, targets, log_diagnostics=False):
        objectness_logits = predictions["objectness"]
        class_logits = predictions["classes"]
        box_predictions = predictions["boxes"]

        _, _, grid_height, grid_width = objectness_logits.shape
        device = objectness_logits.device

        objectness_targets = torch.zeros_like(objectness_logits)

        positive_locations = []
        class_targets = []
        box_targets = []
        target_boxes_norm_xyxy = []

        eps = 1e-6

        for batch_index, target in enumerate(targets):
            box = target["boxes"][0].to(device).float()
            label = target["labels"][0].to(device).long()

            cx, cy, w, h = box_xyxy_to_normalized_cxcywh(box, self.image_size)

            # Clamp center slightly inside (0, 1) so grid cell assignment never hits grid_width/height
            cx_clamped = torch.clamp(cx, eps, 1.0 - eps)
            cy_clamped = torch.clamp(cy, eps, 1.0 - eps)

            grid_x = min(
                max(int(cx_clamped.item() * grid_width), 0),
                grid_width - 1
            )
            grid_y = min(
                max(int(cy_clamped.item() * grid_height), 0),
                grid_height - 1
            )

            offset_x = torch.clamp(cx_clamped * grid_width - grid_x, 0.0, 1.0)
            offset_y = torch.clamp(cy_clamped * grid_height - grid_y, 0.0, 1.0)

            objectness_targets[batch_index, 0, grid_y, grid_x] = 1.0
            positive_locations.append((batch_index, grid_y, grid_x))
            class_targets.append(label)
            box_targets.append(torch.stack([offset_x, offset_y, w, h]))

            gt_x1 = torch.clamp(cx - w / 2.0, 0.0, 1.0)
            gt_y1 = torch.clamp(cy - h / 2.0, 0.0, 1.0)
            gt_x2 = torch.clamp(cx + w / 2.0, 0.0, 1.0)
            gt_y2 = torch.clamp(cy + h / 2.0, 0.0, 1.0)
            target_boxes_norm_xyxy.append(torch.stack([gt_x1, gt_y1, gt_x2, gt_y2]))

        # Objectness loss
        objectness_loss_map = F.binary_cross_entropy_with_logits(
            objectness_logits,
            objectness_targets,
            reduction="none"
        )
        objectness_weights = torch.ones_like(objectness_targets)
        objectness_weights[objectness_targets == 1.0] = self.positive_weight
        objectness_loss = (objectness_loss_map * objectness_weights).mean()

        if log_diagnostics:
            with torch.no_grad():
                pos_scores = torch.sigmoid(objectness_logits[objectness_targets == 1.0])
                neg_scores = torch.sigmoid(objectness_logits[objectness_targets == 0.0])
                print("\nOBJECTNESS DIAGNOSTICS")
                print("Positive mean:", round(pos_scores.mean().item(), 4))
                print("Negative mean:", round(neg_scores.mean().item(), 4))
                print("Positive count:", pos_scores.numel())
                print("Negative count:", neg_scores.numel())

        # Classification loss on positive cells
        predicted_classes = torch.stack([
            class_logits[b, :, gy, gx]
            for b, gy, gx in positive_locations
        ])
        class_targets_tensor = torch.stack(class_targets).long()
        classification_loss = F.cross_entropy(predicted_classes, class_targets_tensor)

        # Bounding-box loss on positive cells
        predicted_boxes = torch.stack([
            box_predictions[b, :, gy, gx]
            for b, gy, gx in positive_locations
        ])
        box_targets_tensor = torch.stack(box_targets).to(device)

        decoded_boxes = torch.stack([
            decode_cell_box_xyxy(predicted_boxes[idx], gx, gy, grid_width, grid_height)
            for idx, (b, gy, gx) in enumerate(positive_locations)
        ])
        target_boxes_tensor = torch.stack(target_boxes_norm_xyxy).to(device)

        bbox_loss = F.smooth_l1_loss(decoded_boxes, target_boxes_tensor)

        total_loss = (
            self.objectness_weight * objectness_loss
            + self.classification_weight * classification_loss
            + self.bbox_weight * bbox_loss
        )

        return total_loss, {
            "objectness": objectness_loss.detach(),
            "classification": classification_loss.detach(),
            "bbox": bbox_loss.detach()
        }


# ==================================================
# 5. CREATE MODEL AND OPTIMIZER
# ==================================================

print("\nCreating FastViT model...")
model = FastViTDetector(
    num_classes=NUM_CLASSES,
    freeze_backbone=not UNFREEZE_BACKBONE
).to(DEVICE)

criterion = FastViTDetectionLoss()

optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ==================================================
# 6. ONE-BATCH TRAINING CHECK
# ==================================================

print("\nChecking one real training batch...")
model.train()

images, targets = next(iter(train_loader))
images = images.to(DEVICE)

optimizer.zero_grad()
predictions = model(images)
loss, loss_parts = criterion(predictions, targets, log_diagnostics=True)

if not torch.isfinite(loss):
    raise RuntimeError("Training loss is not finite!")

loss.backward()
optimizer.step()

print("\nOne-batch training check PASSED")
print("Initial batch loss:", round(loss.item(), 6))
for name, value in loss_parts.items():
    print(f"{name} loss: {value.item():.6f}")


# ==================================================
# 7. TRAIN & VALIDATION FUNCTIONS (WITH VALIDATION IOU)
# ==================================================

def train_one_epoch():
    model.train()
    total_loss = 0.0
    batch_count = 0

    for images, targets in train_loader:
        images = images.to(DEVICE)
        optimizer.zero_grad()

        predictions = model(images)
        loss, _ = criterion(predictions, targets, log_diagnostics=False)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss!")

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

    return total_loss / max(batch_count, 1)


def validate():
    model.eval()
    total_loss = 0.0
    batch_count = 0

    ious = []
    iou_at_050_count = 0
    total_samples = 0

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(DEVICE)
            predictions = model(images)

            loss, _ = criterion(predictions, targets, log_diagnostics=False)
            total_loss += loss.item()
            batch_count += 1

            obj_scores = torch.sigmoid(predictions["objectness"][:, 0])         # [B, H, W]
            cls_probs = F.softmax(predictions["classes"], dim=1)               # [B, C, H, W]
            cls_conf, _ = torch.max(cls_probs, dim=1)                          # [B, H, W]
            combined_scores = obj_scores * cls_conf                            # [B, H, W]

            _, grid_h, grid_w = combined_scores.shape

            for b_idx, target in enumerate(targets):
                total_samples += 1

                flat_idx = int(torch.argmax(combined_scores[b_idx]).item())
                best_y = flat_idx // grid_w
                best_x = flat_idx % grid_w

                pred_box_xyxy = decode_cell_box_xyxy(
                    predictions["boxes"][b_idx, :, best_y, best_x],
                    best_x,
                    best_y,
                    grid_w,
                    grid_h
                )

                gt_box_px = target["boxes"][0].to(DEVICE).float()
                gt_box_xyxy = torch.clamp(gt_box_px / float(IMAGE_SIZE), 0.0, 1.0)

                iou = compute_iou_single(pred_box_xyxy, gt_box_xyxy)
                ious.append(iou)
                if iou >= 0.50:
                    iou_at_050_count += 1

    avg_val_loss = total_loss / max(batch_count, 1)
    mean_val_iou = (sum(ious) / total_samples) if total_samples > 0 else 0.0
    val_iou_50_rate = (iou_at_050_count / total_samples) if total_samples > 0 else 0.0

    return avg_val_loss, mean_val_iou, val_iou_50_rate


# ==================================================
# 8. TRAINING LOOP
# ==================================================

print(f"\nStarting training for {EPOCHS} epochs...")

best_val_loss = float("inf")
best_val_iou = -1.0
history = []

for epoch in range(1, EPOCHS + 1):
    train_loss = train_one_epoch()
    val_loss, mean_val_iou, val_iou_50_rate = validate()

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_mean_iou": mean_val_iou,
        "val_iou_ge_050": val_iou_50_rate
    }
    history.append(record)

    print(
        f"\nEpoch [{epoch}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"Val Mean IoU: {mean_val_iou:.4f} | "
        f"Val IoU>=0.50: {val_iou_50_rate * 100:.2f}%"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_iou = mean_val_iou

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": val_loss,
                "validation_mean_iou": mean_val_iou,
                "validation_iou_ge_050": val_iou_50_rate,
                "class_names": {
                    0: "100lbs_aircraft_bomb",
                    1: "mortar_shell",
                    2: "incindiary_grenade"
                }
            },
            BEST_MODEL_PATH
        )
        print("Best model checkpoint saved (lowest val_loss)!")


# ==================================================
# 9. SAVE TRAINING HISTORY
# ==================================================

HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(HISTORY_PATH, "w", encoding="utf-8") as file:
    json.dump(history, file, indent=4)

print("\nTRAINING COMPLETED!")
print("Best validation loss:", round(best_val_loss, 6))
print("Best val mean IoU (at best val_loss):", round(best_val_iou, 4))
print("Model saved at:", BEST_MODEL_PATH)
print("History saved at:", HISTORY_PATH)