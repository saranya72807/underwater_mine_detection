import json
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F


# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "results" / "checkpoints" / "fastvit_uxo_best.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "results" / "fastvit_test_evaluation.json"
)

IMAGE_SIZE = 256

CONFIDENCE_THRESHOLD = 0.25

IOU_THRESHOLDS = [0.25, 0.50, 0.75]

# Set to True if target["boxes"] is already normalized in [0.0, 1.0].
# Set to False if target["boxes"] is in pixel space (e.g., [0, IMAGE_SIZE]).
TARGET_BOXES_ALREADY_NORMALIZED = False

# Adjust to match how 22_fastvit_detection_model.py encodes box outputs:
#   - OFFSET_MODE: "sigmoid" (0..1 within cell), "none" (already offset), or "tanh" (-1..1)
#   - SIZE_MODE:   "exp" (log-space width/height), "sigmoid" (0..1 normalized), or "none" (0..1 normalized)
OFFSET_MODE = "none"
SIZE_MODE = "none"

DEVICE = torch.device("cpu")

print("Evaluation device:", DEVICE)


# ==================================================
# 2. LOAD PYTHON FILES
# ==================================================

def load_python_file(filename, module_name):
    file_path = PROJECT_ROOT / "python_scripts" / filename

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


dataset_module = load_python_file(
    "21_uxo_dataset_loader.py",
    "uxo_dataset_loader"
)

model_module = load_python_file(
    "22_fastvit_detection_model.py",
    "fastvit_detection_model"
)

test_loader = dataset_module.test_loader
FastViTDetector = model_module.FastViTDetector
class_names = dataset_module.CLASS_NAMES


# ==================================================
# 3. CREATE & LOAD MODEL
# ==================================================

print("\nCreating FastViT model...")
model = FastViTDetector(num_classes=3)

print("\nLoading trained checkpoint...")
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if not isinstance(checkpoint, dict):
    raise ValueError("Unexpected checkpoint format.")

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
    state_dict = checkpoint["model"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("Trained checkpoint loaded successfully!")


# ==================================================
# 4. INTERSECTION OVER UNION (FIXED AREA MULTIPLICATION)
# ==================================================

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)
    intersection = intersection_width * intersection_height

    width1 = max(0.0, box1[2] - box1[0])
    height1 = max(0.0, box1[3] - box1[1])
    width2 = max(0.0, box2[2] - box2[0])
    height2 = max(0.0, box2[3] - box2[1])

    area1 = width1 * height1
    area2 = width2 * height2

    union = area1 + area2 - intersection

    if union <= 0.0:
        return 0.0

    return intersection / union


# ==================================================
# 5. BOX ACTIVATION & GROUND-TRUTH NORMALIZATION HELPERS
# ==================================================

def decode_box_params(raw_tx, raw_ty, raw_tw, raw_th):
    tx_val = torch.tensor(raw_tx, dtype=torch.float32)
    ty_val = torch.tensor(raw_ty, dtype=torch.float32)
    tw_val = torch.tensor(raw_tw, dtype=torch.float32)
    th_val = torch.tensor(raw_th, dtype=torch.float32)

    if OFFSET_MODE == "sigmoid":
        tx = torch.sigmoid(tx_val).item()
        ty = torch.sigmoid(ty_val).item()
    elif OFFSET_MODE == "tanh":
        tx = torch.tanh(tx_val).item()
        ty = torch.tanh(ty_val).item()
    elif OFFSET_MODE == "none":
        tx = tx_val.item()
        ty = ty_val.item()
    else:
        raise ValueError(f"Unsupported OFFSET_MODE: {OFFSET_MODE}")

    if SIZE_MODE == "exp":
        width = torch.exp(torch.clamp(tw_val, min=-10.0, max=4.0)).item()
        height = torch.exp(torch.clamp(th_val, min=-10.0, max=4.0)).item()
    elif SIZE_MODE == "sigmoid":
        width = torch.sigmoid(tw_val).item()
        height = torch.sigmoid(th_val).item()
    elif SIZE_MODE == "none":
        width = max(0.0, tw_val.item())
        height = max(0.0, th_val.item())
    else:
        raise ValueError(f"Unsupported SIZE_MODE: {SIZE_MODE}")

    return tx, ty, width, height


def normalize_gt_box(box_tensor):
    box_list = box_tensor.detach().cpu().float().tolist()
    if TARGET_BOXES_ALREADY_NORMALIZED:
        return [max(0.0, min(1.0, coord)) for coord in box_list]
    return [max(0.0, min(1.0, coord / IMAGE_SIZE)) for coord in box_list]


# ==================================================
# 6. DECODE PREDICTION AT A GRID CELL
# ==================================================

def decode_prediction_at_cell(objectness, classes, boxes, grid_y, grid_x):
    grid_height = objectness.shape[2]
    grid_width = objectness.shape[3]

    objectness_score = torch.sigmoid(
        objectness[0, 0, grid_y, grid_x]
    ).item()

    class_probabilities = F.softmax(
        classes[0, :, grid_y, grid_x],
        dim=0
    )

    class_confidence, class_id = torch.max(
        class_probabilities,
        dim=0
    )

    confidence = objectness_score * class_confidence.item()
    predicted_class = int(class_id.item())

    raw_tx, raw_ty, raw_tw, raw_th = boxes[
        0, :, grid_y, grid_x
    ].tolist()

    tx, ty, width, height = decode_box_params(
        raw_tx, raw_ty, raw_tw, raw_th
    )

    center_x = (grid_x + tx) / grid_width
    center_y = (grid_y + ty) / grid_height

    x1 = center_x - width / 2.0
    y1 = center_y - height / 2.0
    x2 = center_x + width / 2.0
    y2 = center_y + height / 2.0

    predicted_box = [
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2))
    ]

    return predicted_box, predicted_class, confidence


# ==================================================
# 7. SELECT HIGHEST-SCORING GRID CELL
# ==================================================

def decode_best_prediction(objectness, classes, boxes):
    objectness_scores = torch.sigmoid(objectness[0, 0])
    class_probabilities = F.softmax(classes[0], dim=0)
    class_confidence, _ = torch.max(class_probabilities, dim=0)

    combined_scores = objectness_scores * class_confidence
    grid_height, grid_width = combined_scores.shape

    best_index = torch.argmax(combined_scores)
    best_y = int(best_index.item() // grid_width)
    best_x = int(best_index.item() % grid_width)

    prediction = decode_prediction_at_cell(
        objectness,
        classes,
        boxes,
        best_y,
        best_x
    )

    return prediction, best_y, best_x


# ==================================================
# 8. INITIALIZE EVALUATION METRICS
# ==================================================

total_images = 0
detected_images = 0
class_correct = 0
matched_class_correct = 0
matched_detections = 0

confidence_values = []
iou_values = []
gt_cell_iou_values = []

threshold_counts = {threshold: 0 for threshold in IOU_THRESHOLDS}
detection_threshold_counts = {threshold: 0 for threshold in IOU_THRESHOLDS}
gt_cell_threshold_counts = {threshold: 0 for threshold in IOU_THRESHOLDS}

results = []

print("\nStarting test evaluation...\n")


# ==================================================
# 9. EVALUATE TEST DATASET
# ==================================================

with torch.no_grad():
    for batch_index, (images, targets) in enumerate(test_loader):
        images = images.to(DEVICE)

        outputs = model(images)
        objectness = outputs["objectness"]
        classes = outputs["classes"]
        boxes = outputs["boxes"]

        batch_size = images.shape[0]

        for i in range(batch_size):
            total_images += 1

            current_objectness = objectness[i:i+1]
            current_classes = classes[i:i+1]
            current_boxes = boxes[i:i+1]

            target = targets[i]

            ground_truth_box = normalize_gt_box(target["boxes"][0])
            ground_truth_class = int(target["labels"][0].item())
            image_id = int(target["image_id"].item())

            (
                prediction,
                best_y,
                best_x
            ) = decode_best_prediction(
                current_objectness,
                current_classes,
                current_boxes
            )

            predicted_box, predicted_class, confidence = prediction

            iou = calculate_iou(predicted_box, ground_truth_box)
            iou_values.append(iou)
            confidence_values.append(confidence)

            if predicted_class == ground_truth_class:
                class_correct += 1

            detected = confidence >= CONFIDENCE_THRESHOLD
            if detected:
                detected_images += 1

            for threshold in IOU_THRESHOLDS:
                if iou >= threshold:
                    threshold_counts[threshold] += 1
                if detected and iou >= threshold:
                    detection_threshold_counts[threshold] += 1

            correct_detection = detected and iou >= 0.50
            if correct_detection:
                matched_detections += 1
                if predicted_class == ground_truth_class:
                    matched_class_correct += 1

            grid_height = current_objectness.shape[2]
            grid_width = current_objectness.shape[3]

            gt_center_x = (ground_truth_box[0] + ground_truth_box[2]) / 2.0
            gt_center_y = (ground_truth_box[1] + ground_truth_box[3]) / 2.0

            gt_x = min(int(gt_center_x * grid_width), grid_width - 1)
            gt_y = min(int(gt_center_y * grid_height), grid_height - 1)

            (
                gt_predicted_box,
                gt_predicted_class,
                gt_confidence
            ) = decode_prediction_at_cell(
                current_objectness,
                current_classes,
                current_boxes,
                gt_y,
                gt_x
            )

            gt_iou = calculate_iou(gt_predicted_box, ground_truth_box)
            gt_cell_iou_values.append(gt_iou)

            for threshold in IOU_THRESHOLDS:
                if gt_iou >= threshold:
                    gt_cell_threshold_counts[threshold] += 1

            results.append({
                "image_id": image_id,
                "ground_truth_class": class_names[ground_truth_class],
                "predicted_class": class_names[predicted_class],
                "confidence": round(confidence, 4),
                "iou": round(iou, 4),
                "detected": detected,
                "correct_detection_iou_050": correct_detection,
                "predicted_grid_cell": [best_y, best_x],
                "ground_truth_grid_cell": [gt_y, gt_x],
                "ground_truth_cell_confidence": round(gt_confidence, 4),
                "ground_truth_cell_predicted_class": class_names[gt_predicted_class],
                "ground_truth_cell_iou": round(gt_iou, 4),
                "predicted_box_normalized": predicted_box,
                "ground_truth_box_normalized": ground_truth_box
            })

        print(
            f"Processed {total_images} / "
            f"{len(test_loader.dataset)} images"
        )


# ==================================================
# 10. CALCULATE FINAL METRICS
# ==================================================

def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


mean_iou_all = safe_divide(sum(iou_values), total_images)
mean_gt_cell_iou = safe_divide(sum(gt_cell_iou_values), total_images)
classification_accuracy = safe_divide(class_correct, total_images)
matched_classification_accuracy = safe_divide(matched_class_correct, matched_detections)
detection_rate = safe_divide(detected_images, total_images)
mean_confidence = safe_divide(sum(confidence_values), total_images)

iou_success_rates = {}
detection_recall_rates = {}
gt_cell_success_rates = {}

for threshold in IOU_THRESHOLDS:
    label = f"{threshold:.2f}"
    iou_success_rates[label] = safe_divide(threshold_counts[threshold], total_images)
    detection_recall_rates[label] = safe_divide(detection_threshold_counts[threshold], total_images)
    gt_cell_success_rates[label] = safe_divide(gt_cell_threshold_counts[threshold], total_images)


# ==================================================
# 11. DISPLAY EVALUATION RESULTS
# ==================================================

print("\n" + "=" * 60)
print("FASTVIT-T8 UXO TEST EVALUATION RESULTS")
print("=" * 60)

print("\nDATASET INFORMATION")
print("Total test images:", total_images)

print("\nLOCALIZATION PERFORMANCE")
print("Mean IoU (all predictions):", round(mean_iou_all, 4))

for threshold in IOU_THRESHOLDS:
    print(
        f"IoU >= {threshold:.2f}:",
        round(iou_success_rates[f"{threshold:.2f}"] * 100, 2),
        "%"
    )

print("\nCLASSIFICATION PERFORMANCE")
print("Classification accuracy (all images):", round(classification_accuracy * 100, 2), "%")
print("Matched detection classification accuracy:", round(matched_classification_accuracy * 100, 2), "%")

print("\nDETECTION PERFORMANCE")
print("Images above confidence threshold:", detected_images)
print("Detection rate:", round(detection_rate * 100, 2), "%")
print("Average confidence:", round(mean_confidence, 4))

for threshold in IOU_THRESHOLDS:
    print(
        f"Detection recall @ IoU {threshold:.2f}:",
        round(detection_recall_rates[f"{threshold:.2f}"] * 100, 2),
        "%"
    )

print("\nGROUND-TRUTH CELL DIAGNOSTIC")
print("Mean IoU at ground-truth cell:", round(mean_gt_cell_iou, 4))

for threshold in IOU_THRESHOLDS:
    print(
        f"GT cell IoU >= {threshold:.2f}:",
        round(gt_cell_success_rates[f"{threshold:.2f}"] * 100, 2),
        "%"
    )

print("=" * 60)


# ==================================================
# 12. SAVE RESULTS AS JSON
# ==================================================

evaluation = {
    "model": "FastViT-T8",
    "checkpoint": str(CHECKPOINT_PATH),
    "test_images": total_images,
    "confidence_threshold": CONFIDENCE_THRESHOLD,
    "iou_thresholds": IOU_THRESHOLDS,
    "target_boxes_already_normalized": TARGET_BOXES_ALREADY_NORMALIZED,
    "offset_mode": OFFSET_MODE,
    "size_mode": SIZE_MODE,
    "mean_iou_all_predictions": mean_iou_all,
    "iou_success_rates": iou_success_rates,
    "classification_accuracy_all_images": classification_accuracy,
    "matched_detection_classification_accuracy": matched_classification_accuracy,
    "images_above_confidence_threshold": detected_images,
    "detection_rate": detection_rate,
    "mean_confidence": mean_confidence,
    "detection_recall_rates": detection_recall_rates,
    "ground_truth_cell_diagnostic": {
        "mean_iou": mean_gt_cell_iou,
        "iou_success_rates": gt_cell_success_rates
    },
    "results": results
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(evaluation, file, indent=4)

print("\nEvaluation results saved at:")
print(OUTPUT_PATH)
print("\nTEST EVALUATION COMPLETED!")