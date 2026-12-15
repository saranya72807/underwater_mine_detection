
import json
import importlib.util
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "results" / "checkpoints" / "fastvit_uxo_best.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "uxo_visual_comparison"

IMAGE_SIZE = 256
CONFIDENCE_THRESHOLD = 0.25
NUM_IMAGES_TO_VISUALIZE = 8

DEVICE = torch.device("cpu")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Visualization device:", DEVICE)


# --------------------------------------------------
# 2. LOAD PYTHON MODULES
# --------------------------------------------------

def load_python_file(filename, module_name):

    file_path = PROJECT_ROOT / "python_scripts" / filename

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
class_names = dataset_module.CLASS_NAMES

FastViTDetector = model_module.FastViTDetector


# --------------------------------------------------
# 3. CREATE MODEL AND LOAD CHECKPOINT
# --------------------------------------------------

print("\nCreating FastViT model...")

model = FastViTDetector(num_classes=3)

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]

elif "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]

elif "model" in checkpoint and isinstance(
    checkpoint["model"], dict
):
    state_dict = checkpoint["model"]

else:
    state_dict = checkpoint

model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

print("Trained model loaded successfully!")


# --------------------------------------------------
# 4. DECODE MODEL OUTPUTS
# --------------------------------------------------

def get_model_outputs(outputs):

    if isinstance(outputs, dict):

        objectness = outputs.get(
            "objectness",
            outputs.get("objectness_logits")
        )

        classes = outputs.get(
            "classes",
            outputs.get("class_logits")
        )

        boxes = outputs.get("boxes")

    elif isinstance(outputs, (tuple, list)):

        objectness, classes, boxes = outputs

    else:
        raise ValueError("Unknown model output format.")

    if objectness is None or classes is None or boxes is None:
        raise ValueError("Could not read model outputs.")

    return objectness, classes, boxes


def decode_prediction(objectness, classes, boxes):

    objectness_scores = torch.sigmoid(
        objectness[0, 0]
    )

    class_probabilities = torch.softmax(
        classes[0],
        dim=0
    )

    class_confidence, class_ids = torch.max(
        class_probabilities,
        dim=0
    )

    combined_scores = (
        objectness_scores * class_confidence
    )

    grid_height, grid_width = objectness_scores.shape

    best_index = torch.argmax(combined_scores)

    best_y = int(best_index.item() // grid_width)
    best_x = int(best_index.item() % grid_width)

    confidence = combined_scores[best_y, best_x].item()

    predicted_class = int(
        class_ids[best_y, best_x].item()
    )

    tx, ty, width, height = boxes[
        0, :, best_y, best_x
    ].tolist()

    center_x = (best_x + tx) / grid_width
    center_y = (best_y + ty) / grid_height

    x1 = center_x - width / 2
    y1 = center_y - height / 2
    x2 = center_x + width / 2
    y2 = center_y + height / 2

    predicted_box = [
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2))
    ]

    return predicted_box, predicted_class, confidence


# --------------------------------------------------
# 5. CONVERT IMAGE BACK TO NORMAL RGB
# --------------------------------------------------

def denormalize_image(image):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = image.cpu() * std + mean

    image = torch.clamp(image, 0, 1)

    return image.permute(1, 2, 0).numpy()


# --------------------------------------------------
# 6. DRAW BOUNDING BOXES
# --------------------------------------------------

def draw_box(ax, box, color, label):

    x1, y1, x2, y2 = box

    x1 *= IMAGE_SIZE
    y1 *= IMAGE_SIZE
    x2 *= IMAGE_SIZE
    y2 *= IMAGE_SIZE

    rectangle = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor=color,
        facecolor="none"
    )

    ax.add_patch(rectangle)

    ax.text(
        x1,
        max(0, y1 - 5),
        label,
        color="white",
        fontsize=8,
        backgroundcolor=color
    )


# --------------------------------------------------
# 7. GENERATE VISUAL COMPARISONS
# --------------------------------------------------

print("\nGenerating prediction visualizations...\n")

image_count = 0
summary = []

with torch.no_grad():

    for images, targets in test_loader:

        outputs = model(images.to(DEVICE))

        objectness, classes, boxes = get_model_outputs(
            outputs
        )

        for i in range(images.shape[0]):

            if image_count >= NUM_IMAGES_TO_VISUALIZE:
                break

            predicted_box, predicted_class, confidence = (
                decode_prediction(
                    objectness[i:i+1],
                    classes[i:i+1],
                    boxes[i:i+1]
                )
            )

            target = targets[i]

            ground_truth_box = (
                target["boxes"][0] / IMAGE_SIZE
            ).tolist()

            ground_truth_class = int(
                target["labels"][0].item()
            )

            image = denormalize_image(images[i])

            fig, ax = plt.subplots(figsize=(8, 8))

            ax.imshow(image)

            # Ground-truth box: GREEN
            draw_box(
                ax,
                ground_truth_box,
                "lime",
                "Ground Truth: " +
                class_names[ground_truth_class]
            )

            # Predicted box: RED
            draw_box(
                ax,
                predicted_box,
                "red",
                "Prediction: " +
                class_names[predicted_class] +
                f" ({confidence:.2f})"
            )

            if confidence < CONFIDENCE_THRESHOLD:
                prediction_status = "LOW CONFIDENCE"
            else:
                prediction_status = "PREDICTION ABOVE THRESHOLD"

            ax.set_title(
                f"Test Image {image_count + 1} | "
                f"{prediction_status}"
            )

            ax.axis("off")

            output_file = (
                OUTPUT_DIR /
                f"prediction_{image_count + 1:02d}.png"
            )

            plt.savefig(
                output_file,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close(fig)

            summary.append({
                "image_number": image_count + 1,
                "ground_truth_class": class_names[
                    ground_truth_class
                ],
                "predicted_class": class_names[
                    predicted_class
                ],
                "confidence": round(confidence, 4),
                "ground_truth_box": ground_truth_box,
                "predicted_box": predicted_box,
                "confidence_threshold_passed": (
                    confidence >= CONFIDENCE_THRESHOLD
                )
            })

            image_count += 1

        if image_count >= NUM_IMAGES_TO_VISUALIZE:
            break


# --------------------------------------------------
# 8. SAVE SUMMARY
# --------------------------------------------------

summary_file = OUTPUT_DIR / "visualization_summary.json"

with open(summary_file, "w") as file:
    json.dump(summary, file, indent=4)

print("\nVISUALIZATION COMPLETED!")
print("Images generated:", image_count)
print("Output folder:", OUTPUT_DIR)
print("Summary file:", summary_file)
