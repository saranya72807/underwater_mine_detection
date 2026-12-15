import torch
import torch.nn as nn
import timm


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_NAME = "fastvit_t8.apple_in1k"

IMAGE_SIZE = 256
NUM_CLASSES = 3
HIDDEN_CHANNELS = 256
FREEZE_BACKBONE = False


# ==================================================
# 2. FASTVIT DETECTION MODEL
# ==================================================

class FastViTDetector(nn.Module):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        hidden_channels=HIDDEN_CHANNELS,
        freeze_backbone=FREEZE_BACKBONE,
        pretrained=True
    ):
        super().__init__()

        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone

        print(f"Loading FastViT backbone ({MODEL_NAME})...")

        try:
            self.backbone = timm.create_model(
                MODEL_NAME,
                pretrained=pretrained,
                num_classes=0
            )
        except Exception as exc:
            if pretrained:
                print(
                    f"Warning: Could not load pretrained weights ({exc}). "
                    "Falling back to randomly initialized backbone."
                )
                self.backbone = timm.create_model(
                    MODEL_NAME,
                    pretrained=False,
                    num_classes=0
                )
            else:
                raise

        if not hasattr(self.backbone, "num_features"):
            raise AttributeError(
                f"Backbone '{MODEL_NAME}' does not expose 'num_features'."
            )

        feature_channels = self.backbone.num_features
        print("FastViT feature channels:", feature_channels)

        self._apply_backbone_freeze_state()

        # ------------------------------------------
        # Detection head (bias=True to match saved checkpoint keys)
        # Channels: 1 (objectness logit) + num_classes (class logits) + 4 (box coords in [0, 1])
        # ------------------------------------------
        self.detection_head = nn.Sequential(
            nn.Conv2d(
                feature_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=True
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=True
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                1 + self.num_classes + 4,
                kernel_size=1,
                bias=True
            )
        )

        print("Detection head created successfully!")

    def _apply_backbone_freeze_state(self):
        requires_grad = not self.freeze_backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = requires_grad

        if self.freeze_backbone:
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _extract_features(self, images):
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone.forward_features(images)
        else:
            features = self.backbone.forward_features(images)

        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise ValueError(
                f"Expected 4D spatial feature map [B, C, H, W] from backbone, "
                f"got shape {getattr(features, 'shape', type(features))}."
            )

        return features

    def forward(self, images):
        features = self._extract_features(images)
        predictions = self.detection_head(features)

        # Raw logits for objectness and class scores
        objectness = predictions[:, 0:1, :, :]
        class_logits = predictions[:, 1:1 + self.num_classes, :, :]

        # Bounding-box outputs mapped to [0.0, 1.0] via sigmoid
        bbox_logits = predictions[:, 1 + self.num_classes:, :, :]
        bbox_predictions = torch.sigmoid(bbox_logits)

        return {
            "objectness": objectness,
            "classes": class_logits,
            "boxes": bbox_predictions
        }


# ==================================================
# 3. MODEL TESTING
# ==================================================

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("FASTVIT-T8 OBJECT DETECTION MODEL TEST")
    print("=" * 55)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = FastViTDetector(
        num_classes=NUM_CLASSES,
        freeze_backbone=FREEZE_BACKBONE
    ).to(device)

    model.eval()

    dummy_images = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    print("\nInput image shape:", dummy_images.shape)

    with torch.no_grad():
        outputs = model(dummy_images)

    print("\nMODEL OUTPUTS")
    print("Objectness shape:", outputs["objectness"].shape)
    print("Class prediction shape:", outputs["classes"].shape)
    print("Bounding box shape:", outputs["boxes"].shape)
    print(
        "Bounding box min/max:",
        round(outputs["boxes"].min().item(), 4),
        round(outputs["boxes"].max().item(), 4)
    )

    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("\nMODEL PARAMETERS")
    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)
    print("Frozen parameters:", total_parameters - trainable_parameters)

    print("\n" + "=" * 55)
    print("FASTVIT DETECTION MODEL TEST COMPLETED!")
    print("=" * 55)