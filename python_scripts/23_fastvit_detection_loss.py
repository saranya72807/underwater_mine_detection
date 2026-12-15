
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================================================
# 1. CONFIGURATION
# ==================================================

IMAGE_SIZE = 256
NUM_CLASSES = 3

OBJECTNESS_WEIGHT = 1.0
CLASSIFICATION_WEIGHT = 1.0
BBOX_WEIGHT = 5.0

POSITIVE_WEIGHT = 8.0


# ==================================================
# 2. FASTVIT DETECTION LOSS
# ==================================================

class FastViTDetectionLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.bbox_loss = nn.SmoothL1Loss()

    def forward(self, predictions, targets):

        objectness_logits = predictions["objectness"]
        class_logits = predictions["classes"]
        bbox_predictions = predictions["boxes"]

        batch_size, _, grid_height, grid_width = (
            objectness_logits.shape
        )

        device = objectness_logits.device

        # ------------------------------------------
        # Create empty objectness targets
        # ------------------------------------------

        objectness_targets = torch.zeros_like(
            objectness_logits
        )

        positive_locations = []

        bbox_targets = []
        class_targets = []

        # ------------------------------------------
        # Assign each object to its grid cell
        # ------------------------------------------

        for batch_index, target in enumerate(targets):

            # Current image has one annotated object
            box = target["boxes"][0].to(device)

            class_id = target["labels"][0].to(device)

            x1, y1, x2, y2 = box

            # Convert pixel coordinates to normalized values
            center_x = ((x1 + x2) / 2.0) / IMAGE_SIZE
            center_y = ((y1 + y2) / 2.0) / IMAGE_SIZE

            box_width = (x2 - x1) / IMAGE_SIZE
            box_height = (y2 - y1) / IMAGE_SIZE

            # Find responsible grid cell
            grid_x = min(
                int(center_x.item() * grid_width),
                grid_width - 1
            )

            grid_y = min(
                int(center_y.item() * grid_height),
                grid_height - 1
            )

            # Calculate center offset inside grid cell
            offset_x = center_x * grid_width - grid_x
            offset_y = center_y * grid_height - grid_y

            # Target format:
            # [center_offset_x, center_offset_y, width, height]

            bbox_target = torch.stack([
                offset_x,
                offset_y,
                box_width,
                box_height
            ])

            # Mark responsible cell as positive
            objectness_targets[
                batch_index, 0, grid_y, grid_x
            ] = 1.0

            positive_locations.append(
                (batch_index, grid_y, grid_x)
            )

            bbox_targets.append(bbox_target)

            class_targets.append(class_id)

        # ------------------------------------------
        # 3. OBJECTNESS LOSS
        # ------------------------------------------

        objectness_loss_map = F.binary_cross_entropy_with_logits(
            objectness_logits,
            objectness_targets,
            reduction="none"
        )

        # Give positive object cells more importance
        objectness_weights = torch.ones_like(
            objectness_targets
        )

        objectness_weights[
            objectness_targets == 1
        ] = POSITIVE_WEIGHT

        objectness_loss = (
            objectness_loss_map * objectness_weights
        ).mean()

        # ------------------------------------------
        # 4. CLASSIFICATION AND BBOX LOSS
        # ------------------------------------------

        predicted_classes = []
        predicted_boxes = []

        for batch_index, grid_y, grid_x in positive_locations:

            predicted_classes.append(
                class_logits[
                    batch_index, :, grid_y, grid_x
                ]
            )

            predicted_boxes.append(
                bbox_predictions[
                    batch_index, :, grid_y, grid_x
                ]
            )

        predicted_classes = torch.stack(
            predicted_classes
        )

        predicted_boxes = torch.stack(
            predicted_boxes
        )

        class_targets = torch.stack(
            class_targets
        ).long()

        bbox_targets = torch.stack(
            bbox_targets
        ).to(device)

        classification_loss = F.cross_entropy(
            predicted_classes,
            class_targets
        )

        bbox_loss = self.bbox_loss(
            predicted_boxes,
            bbox_targets
        )

        # ------------------------------------------
        # 5. TOTAL LOSS
        # ------------------------------------------

        total_loss = (
            OBJECTNESS_WEIGHT * objectness_loss
            +
            CLASSIFICATION_WEIGHT * classification_loss
            +
            BBOX_WEIGHT * bbox_loss
        )

        return {
            "total_loss": total_loss,
            "objectness_loss": objectness_loss,
            "classification_loss": classification_loss,
            "bbox_loss": bbox_loss
        }


# ==================================================
# 6. TEST LOSS FUNCTION
# ==================================================

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("FASTVIT DETECTION LOSS TEST")
    print("=" * 55)

    device = torch.device("cpu")

    batch_size = 4
    grid_size = 8

    # Create simulated model predictions
    predictions = {
        "objectness": torch.randn(
            batch_size, 1, grid_size, grid_size,
            requires_grad=True
        ),

        "classes": torch.randn(
            batch_size, NUM_CLASSES, grid_size, grid_size,
            requires_grad=True
        ),

        "boxes": torch.sigmoid(
            torch.randn(
                batch_size, 4, grid_size, grid_size,
                requires_grad=True
            )
        )
    }

    # Create sample targets in the same format
    # as our UXO dataset loader.

    targets = []

    for i in range(batch_size):

        targets.append({
            "boxes": torch.tensor([
                [70.0, 80.0, 170.0, 180.0]
            ]),

            "labels": torch.tensor([i % NUM_CLASSES]),

            "image_id": torch.tensor(i),

            "original_size": torch.tensor([1920, 1080])
        })

    # Create loss function
    criterion = FastViTDetectionLoss()

    # Calculate losses
    losses = criterion(predictions, targets)

    print("\nLOSS RESULTS")

    for name, value in losses.items():

        print(f"{name}: {value.item():.6f}")

    # Check gradients
    losses["total_loss"].backward()

    print("\nGRADIENT CHECK")

    print(
        "Objectness gradients:",
        predictions["objectness"].grad is not None
    )

    print(
        "Classification gradients:",
        predictions["classes"].grad is not None
    )

    print(
        "Bounding-box gradients:",
        predictions["boxes"].grad_fn is not None
    )

    print("\n" + "=" * 55)
    print("DETECTION LOSS TEST COMPLETED!")
    print("=" * 55)
