
import torch
import timm

print("=" * 50)
print("FASTVIT PRETRAINED MODEL TEST")
print("=" * 50)

# Check device
device = torch.device("cpu")
print("Device:", device)

# Load pretrained FastViT-T8
print("\nLoading pretrained FastViT-T8...")

model = timm.create_model(
    "fastvit_t8.apple_in1k",
    pretrained=True,
    num_classes=0
)

model = model.to(device)
model.eval()

print("FastViT-T8 loaded successfully!")

# Create a sample RGB image tensor
dummy_input = torch.randn(1, 3, 256, 256).to(device)

# Extract image features
print("\nExtracting image features...")

with torch.no_grad():
    features = model.forward_features(dummy_input)

print("Feature extraction successful!")
print("Feature shape:", features.shape)

# Model information
total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nMODEL INFORMATION")
print("-----------------")
print("Architecture: FastViT-T8")
print("Pretrained: ImageNet-1K")
print("Parameters:", f"{total_parameters:,}")
print("Output shape:", features.shape)

print("\nFastViT test completed successfully!")
