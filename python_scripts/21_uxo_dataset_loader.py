
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_DIR = (
    PROJECT_ROOT / "processed_datasets" / "annotations"
)

IMAGE_SIZE = 256
BATCH_SIZE = 4
NUM_CLASSES = 3

CLASS_NAMES = {
    0: "100lbs_aircraft_bomb",
    1: "mortar_shell",
    2: "incindiary_grenade"
}


# ==================================================
# 2. IMAGE TRANSFORMATIONS
# ==================================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# 3. CUSTOM UXO DATASET
# ==================================================

class UXODataset(Dataset):

    def __init__(self, annotation_file):

        self.annotation_file = Path(annotation_file)

        if not self.annotation_file.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {self.annotation_file}"
            )

        with open(
            self.annotation_file,
            "r",
            encoding="utf-8"
        ) as file:
            self.annotations = json.load(file)

        if not isinstance(self.annotations, list):
            raise ValueError(
                f"Expected a list in {self.annotation_file.name}"
            )

        print(
            f"Loaded {len(self.annotations)} records from "
            f"{self.annotation_file.name}"
        )

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):

        item = self.annotations[index]

        # Load image
        image_path = PROJECT_ROOT / item["image_path"]

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(image_path).convert("RGB")

        # Verify original dimensions
        original_width, original_height = image.size

        if (
            original_width != item["image_width"]
            or original_height != item["image_height"]
        ):
            raise ValueError(
                f"Image dimensions mismatch: {image_path}"
            )

        # Load normalized bounding box
        x1, y1, x2, y2 = item["bbox_normalized_xyxy"]

        bbox = torch.tensor(
            [
                x1 * IMAGE_SIZE,
                y1 * IMAGE_SIZE,
                x2 * IMAGE_SIZE,
                y2 * IMAGE_SIZE
            ],
            dtype=torch.float32
        )

        # Load class ID
        class_id = int(item["class_id"])

        if class_id not in CLASS_NAMES:
            raise ValueError(
                f"Invalid class ID: {class_id}"
            )

        label = torch.tensor(
            class_id,
            dtype=torch.long
        )

        # Transform image
        image = image_transform(image)

        # Prepare target
        target = {
            "boxes": bbox.unsqueeze(0),
            "labels": label.unsqueeze(0),
            "image_id": torch.tensor(index),
            "original_size": torch.tensor(
                [original_width, original_height]
            )
        }

        return image, target


# ==================================================
# 4. CREATE DATASETS
# ==================================================

train_dataset = UXODataset(
    ANNOTATION_DIR / "uxo_train.json"
)

val_dataset = UXODataset(
    ANNOTATION_DIR / "uxo_val.json"
)

test_dataset = UXODataset(
    ANNOTATION_DIR / "uxo_test.json"
)


# ==================================================
# 5. CUSTOM COLLATE FUNCTION
# ==================================================

# Keeps each target as a separate dictionary.
# This avoids PyTorch's default dictionary batching
# behavior causing confusion during target access.

def uxo_collate_fn(batch):

    images = torch.stack(
        [item[0] for item in batch]
    )

    targets = [
        item[1] for item in batch
    ]

    return images, targets


# ==================================================
# 6. CREATE DATALOADERS
# ==================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    collate_fn=uxo_collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=uxo_collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=uxo_collate_fn
)


# ==================================================
# 7. TEST DATASET LOADING
# ==================================================

if __name__ == "__main__":

    print("\n" + "=" * 50)
    print("TESTING UXO DATASET LOADER")
    print("=" * 50)

    images, targets = next(iter(train_loader))

    print("\nTRAINING BATCH")
    print("Image batch shape:", images.shape)
    print("Number of images:", len(targets))

    print("\nFIRST IMAGE TARGET")

    print("Bounding boxes:", targets[0]["boxes"])
    print("Class labels:", targets[0]["labels"])

    class_id = targets[0]["labels"].item()

    print("Class ID:", class_id)
    print("Class name:", CLASS_NAMES[class_id])

    print("\nDATASET SIZES")
    print("Training:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Testing:", len(test_dataset))

    print("\n" + "=" * 50)
    print("DATASET LOADER TEST COMPLETED!")
    print("=" * 50)
