
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

UXO_ROOT = (
    PROJECT_ROOT
    / "original_datasets"
    / "UXO"
    / "uxo_samples"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "uxo_visual_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. SETTINGS
# --------------------------------------------------

# Select the recording folder
RECORDING_NAME = "2023-09-21_123500"
FRAME_NUMBER = "0300"
# Official UXO dataset convention:
# GoPro annotation coordinates must be multiplied by 3.
RGB_SCALE = 3


# --------------------------------------------------
# 3. FIND RECORDING FILES
# --------------------------------------------------

recording_dir = UXO_ROOT / RECORDING_NAME

rgb_dir = recording_dir / "gopro"
sonar_dir = recording_dir / "aris_polar"
labels_dir = recording_dir / "labels"

rgb_path = rgb_dir / f"{FRAME_NUMBER}.jpg"
sonar_path = sonar_dir / f"{FRAME_NUMBER}.png"
label_path = labels_dir / f"{FRAME_NUMBER}.json"


# --------------------------------------------------
# 4. CHECK FILES
# --------------------------------------------------

required_files = [
    rgb_path,
    sonar_path,
    label_path
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found:\n{file_path}"
        )


# --------------------------------------------------
# 5. READ ANNOTATION
# --------------------------------------------------

with open(label_path, "r", encoding="utf-8") as file:
    label = json.load(file)

object_class = label["class"]

# Original annotation coordinates
original_box = (
    label["x_min"],
    label["y_min"],
    label["x_max"],
    label["y_max"]
)

# Convert annotation coordinates to GoPro
# full-resolution image coordinates.
scaled_box = (
    original_box[0] * RGB_SCALE,
    original_box[1] * RGB_SCALE,
    original_box[2] * RGB_SCALE,
    original_box[3] * RGB_SCALE
)

print("\nANNOTATION INFORMATION")
print("----------------------")
print("Recording:", RECORDING_NAME)
print("Frame:", FRAME_NUMBER)
print("Object class:", object_class)
print("Original box:", original_box)
print("Scaled RGB box:", scaled_box)


# --------------------------------------------------
# 6. LOAD RGB IMAGE
# --------------------------------------------------

rgb_image = Image.open(rgb_path).convert("RGB")

rgb_width, rgb_height = rgb_image.size

print("\nRGB IMAGE")
print("---------")
print("Width:", rgb_width)
print("Height:", rgb_height)

# Check that the scaled box fits inside the image.
x_min, y_min, x_max, y_max = scaled_box

if not (
    0 <= x_min < x_max <= rgb_width
    and 0 <= y_min < y_max <= rgb_height
):
    raise ValueError(
        "Scaled bounding box is outside the RGB image.\n"
        f"Image size: {rgb_image.size}\n"
        f"Bounding box: {scaled_box}"
    )

# Draw the bounding box on RGB only.
draw = ImageDraw.Draw(rgb_image)

draw.rectangle(
    scaled_box,
    outline="red",
    width=5
)

# Add class name above the box.
try:
    font = ImageFont.truetype("arial.ttf", 24)
except OSError:
    font = ImageFont.load_default()

text_y = max(0, int(y_min) - 30)

draw.text(
    (int(x_min), text_y),
    object_class,
    fill="yellow",
    font=font,
    stroke_width=2,
    stroke_fill="black"
)


# --------------------------------------------------
# 7. LOAD SONAR IMAGE
# --------------------------------------------------

# Important:
# The RGB annotation coordinates are not directly
# applied to the sonar image.
sonar_image = Image.open(sonar_path).convert("RGB")

sonar_width, sonar_height = sonar_image.size

print("\nSONAR IMAGE")
print("-----------")
print("Width:", sonar_width)
print("Height:", sonar_height)


# --------------------------------------------------
# 8. SAVE OUTPUT IMAGES
# --------------------------------------------------

rgb_output = (
    OUTPUT_DIR
    / f"{FRAME_NUMBER}_RGB_scaled.jpg"
)

sonar_output = (
    OUTPUT_DIR
    / f"{FRAME_NUMBER}_SONAR_unannotated.jpg"
)

rgb_image.save(rgb_output)
sonar_image.save(sonar_output)


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\nOUTPUT FILES")
print("------------")
print("RGB:", rgb_output)
print("SONAR:", sonar_output)

print("\nDone! Images saved successfully.")
