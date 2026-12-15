
import json
import importlib.util
from pathlib import Path

import torch


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = PROJECT_ROOT / "python_scripts"

CHECKPOINT_PATH = (
    PROJECT_ROOT / "results" / "checkpoints" / "fastvit_uxo_best.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "results" / "bbox_debug_report.json"
)

IMAGE_SIZE = 256
NUM_IMAGES = 10
DEVICE = torch.device("cpu")


# ==================================================
# 2. LOAD PYTHON MODULES
# ==================================================

def load_python_file(filename, module_name):

    path = SCRIPT_DIR / filename

    spec = importlib.util.spec_from_file_location(
        module_name,
        path
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load: {path}")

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


# ==================================================
# 3. LOAD TRAINED MODEL
# ==================================================

model = model_module.FastViTDetector(num_classes=3)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

model.to(DEVICE)
model.eval()


# ==================================================
# 4. IOU FUNCTION
# ==================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0.0, x2 - x1) *
        max(0.0, y2 - y1)
    )

    area1 = (
        max(0.0, box1[2] - box1[0]) *
        max(0.0, box1[3] - box1[1])
    )

    area2 = (
        max(0.0, box2[2] - box2[0]) *
        max(0.0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


# ==================================================
# 5. BOX DECODING
# ==================================================

def decode_box(box_values, grid_x, grid_y, grid_width, grid_height):

    tx, ty, width, height = box_values.tolist()

    center_x = (grid_x + tx) / grid_width
    center_y = (grid_y + ty) / grid_height

    return [
        max(0.0, min(1.0, center_x - width / 2)),
        max(0.0, min(1.0, center_y - height / 2)),
        max(0.0, min(1.0, center_x + width / 2)),
        max(0.0, min(1.0, center_y + height / 2))
    ]


# ==================================================
# 6. COMPARE GROUND-TRUTH AND PREDICTED CELLS
# ==================================================

report = []

test_dataset = dataset_module.test_dataset

number_of_images = min(NUM_IMAGES, len(test_dataset))

print("\nGROUND-TRUTH CELL VS BEST PREDICTED CELL")
print("=" * 70)


with torch.no_grad():

    for index in range(number_of_images):

        image, target = test_dataset[index]

        outputs = model(image.unsqueeze(0).to(DEVICE))

        objectness = torch.sigmoid(
            outputs["objectness"][0, 0]
        )

        class_probs = torch.softmax(
            outputs["classes"][0],
            dim=0
        )

        class_confidence, class_ids = class_probs.max(dim=0)

        combined_scores = objectness * class_confidence

        grid_height, grid_width = objectness.shape

        # ------------------------------------------
        # Ground-truth box and grid cell
        # ------------------------------------------

        gt_box = (
            target["boxes"][0] / IMAGE_SIZE
        ).tolist()

        gt_center_x = (gt_box[0] + gt_box[2]) / 2
        gt_center_y = (gt_box[1] + gt_box[3]) / 2

        gt_grid_x = min(
            int(gt_center_x * grid_width),
            grid_width - 1
        )

        gt_grid_y = min(
            int(gt_center_y * grid_height),
            grid_height - 1
        )

        gt_class = int(target["labels"][0].item())

        # ------------------------------------------
        # Best predicted cell
        # ------------------------------------------

        best_index = combined_scores.argmax()

        best_y = int(best_index.item() // grid_width)
        best_x = int(best_index.item() % grid_width)

        # ------------------------------------------
        # Scores at both cells
        # ------------------------------------------

        gt_objectness = objectness[gt_grid_y, gt_grid_x].item()

        gt_class_probability = class_probs[
            gt_class, gt_grid_y, gt_grid_x
        ].item()

        gt_combined_score = combined_scores[
            gt_grid_y, gt_grid_x
        ].item()

        best_objectness = objectness[best_y, best_x].item()
        best_class_confidence = class_confidence[best_y, best_x].item()
        best_combined_score = combined_scores[best_y, best_x].item()

        gt_cell_class = int(
            class_ids[gt_grid_y, gt_grid_x].item()
        )

        best_cell_class = int(
            class_ids[best_y, best_x].item()
        )

        # ------------------------------------------
        # Decode box at ground-truth cell
        # ------------------------------------------

        gt_cell_box_values = outputs["boxes"][
            0, :, gt_grid_y, gt_grid_x
        ]

        gt_cell_predicted_box = decode_box(
            gt_cell_box_values,
            gt_grid_x,
            gt_grid_y,
            grid_width,
            grid_height
        )

        # ------------------------------------------
        # Decode box at best predicted cell
        # ------------------------------------------

        best_cell_box_values = outputs["boxes"][
            0, :, best_y, best_x
        ]

        best_cell_predicted_box = decode_box(
            best_cell_box_values,
            best_x,
            best_y,
            grid_width,
            grid_height
        )

        gt_cell_iou = calculate_iou(
            gt_cell_predicted_box,
            gt_box
        )

        best_cell_iou = calculate_iou(
            best_cell_predicted_box,
            gt_box
        )

        # ------------------------------------------
        # Save results
        # ------------------------------------------

        result = {
            "image_index": index,

            "ground_truth_class": gt_class,

            "ground_truth_grid": [
                gt_grid_x,
                gt_grid_y
            ],

            "best_predicted_grid": [
                best_x,
                best_y
            ],

            "ground_truth_cell_scores": {
                "objectness": gt_objectness,
                "correct_class_probability": gt_class_probability,
                "combined_score": gt_combined_score,
                "predicted_class": gt_cell_class
            },

            "best_cell_scores": {
                "objectness": best_objectness,
                "class_confidence": best_class_confidence,
                "combined_score": best_combined_score,
                "predicted_class": best_cell_class
            },

            "ground_truth_box": gt_box,

            "box_from_ground_truth_cell": gt_cell_predicted_box,
            "iou_from_ground_truth_cell": gt_cell_iou,

            "box_from_best_cell": best_cell_predicted_box,
            "iou_from_best_cell": best_cell_iou
        }

        report.append(result)

        print(f"\nIMAGE {index + 1}")
        print("-" * 50)

        print("GT grid:", (gt_grid_x, gt_grid_y))
        print("Best predicted grid:", (best_x, best_y))

        print("\nGROUND-TRUTH CELL")
        print("Objectness:", round(gt_objectness, 4))
        print("Correct class probability:", round(gt_class_probability, 4))
        print("Combined score:", round(gt_combined_score, 4))
        print("Predicted class:", gt_cell_class)
        print("Predicted box:", [round(v, 3) for v in gt_cell_predicted_box])
        print("IoU:", round(gt_cell_iou, 4))

        print("\nBEST PREDICTED CELL")
        print("Objectness:", round(best_objectness, 4))
        print("Class confidence:", round(best_class_confidence, 4))
        print("Combined score:", round(best_combined_score, 4))
        print("Predicted class:", best_cell_class)
        print("Predicted box:", [round(v, 3) for v in best_cell_predicted_box])
        print("IoU:", round(best_cell_iou, 4))


# ==================================================
# 7. SAVE REPORT
# ==================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\n" + "=" * 70)
print("DEBUGGING COMPLETED")
print("Report saved:", OUTPUT_PATH)
print("=" * 70)
